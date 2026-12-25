"""Find and redact personal and secret data.

Two kinds, handled differently:

- Sensitive: card numbers, US social security numbers, IBANs, API keys and passwords.
  Support never needs them, so they are removed from the customer's message before the
  agent, the conversation history or any trace sees them.
- Contact: email addresses and phone numbers. The agent needs the email to look up an
  account, so these stay in the conversation, but are masked in traces, logs and
  long-term memory excerpts.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_card(match: re.Match[str]) -> bool:
    digits = re.sub(r"\D", "", match.group(0))
    return 13 <= len(digits) <= 19 and _luhn_ok(digits)


def _is_phone(match: re.Match[str]) -> bool:
    digits = re.sub(r"\D", "", match.group(0))
    return 9 <= len(digits) <= 15


@dataclass(frozen=True)
class Rule:
    kind: str
    pattern: re.Pattern[str]
    replacement: str
    sensitive: bool
    accept: Callable[[re.Match[str]], bool] | None = None
    # Only this regex group is replaced (for "password: hunter2", keep "password:").
    group: int = 0


RULES = (
    Rule("card", re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])"), "[card number removed]",
         True, _is_card),
    Rule("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[ID number removed]", True),
    Rule("iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
         "[bank account removed]", True),
    Rule("secret", re.compile(
        r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{10,}\b|\bsk-[A-Za-z0-9_-]{20,}"
        r"|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b"), "[secret removed]", True),
    Rule("password", re.compile(
        r"(?i)\b(?:password|passcode|passwd|pwd)\b\s*(?:is|was|:|=)\s*[\"']?"
        r"((?=[^\s\"']*[\d!@#$%^&*])[^\s\"']{4,})"),
         "[password removed]", True, group=1),
    Rule("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]", False),
    Rule("phone", re.compile(r"(?<![\w-])\+?\(?\d[\d ().-]{7,}\d(?![\w-])"), "[phone]", False,
         _is_phone),
)
SENSITIVE_KINDS = frozenset(r.kind for r in RULES if r.sensitive)
ALL_KINDS = frozenset(r.kind for r in RULES)
PLACEHOLDERS = {r.kind: r.replacement for r in RULES}


@dataclass(frozen=True)
class Redaction:
    text: str
    kinds: tuple[str, ...]  # what was found, in order, without duplicates

    @property
    def changed(self) -> bool:
        return bool(self.kinds)


def redact(text: str, kinds: frozenset[str] = ALL_KINDS) -> Redaction:
    found: list[str] = []
    for rule in RULES:
        if rule.kind not in kinds:
            continue

        def replace(match: re.Match[str], rule: Rule = rule) -> str:
            if rule.accept and not rule.accept(match):
                return match.group(0)
            if rule.kind not in found:
                found.append(rule.kind)
            if rule.group:
                start, end = match.span(rule.group)
                offset = match.start()
                whole = match.group(0)
                return whole[: start - offset] + rule.replacement + whole[end - offset:]
            return rule.replacement

        text = rule.pattern.sub(replace, text)
    return Redaction(text, tuple(found))


def redact_sensitive(text: str) -> Redaction:
    """Remove what support never needs (cards, IDs, bank accounts, secrets, passwords)."""
    return redact(text, SENSITIVE_KINDS)


def mask_trace(*, data: Any, **kwargs: Any) -> Any:
    """Langfuse mask function: traces never hold emails, phone numbers or secrets."""
    return mask_everything(data)


def mask_everything(data: Any) -> Any:
    """Redact all PII in any nested structure of strings: for traces and logs."""
    if isinstance(data, str):
        return redact(data).text
    if isinstance(data, dict):
        return {key: mask_everything(value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return type(data)(mask_everything(value) for value in data)
    return data
