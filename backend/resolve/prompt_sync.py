"""Push the repo's prompts to Langfuse prompt management.

    PYTHONPATH=backend python -m resolve.prompt_sync            # push changed prompts
    PYTHONPATH=backend python -m resolve.prompt_sync --dry-run  # only show what would change

A prompt is pushed as a new version, labelled PROMPT_LABEL (default "production"), only when
its text differs from the version Langfuse serves under that label. Edits made in the
Langfuse UI are not overwritten unless the repo version changes too.
"""

import argparse
import sys
from typing import Any

from resolve.config import get_settings
from resolve.graph.prompts import LOCAL_PROMPTS


def _current(client: Any, name: str, label: str) -> str | None:
    try:
        return client.get_prompt(name, label=label, type="text", cache_ttl_seconds=0).prompt
    except Exception:  # not created yet
        return None


def sync(client: Any, label: str, dry_run: bool = False) -> list[str]:
    """Push every prompt whose text changed; return their names."""
    changed = []
    for name, text in LOCAL_PROMPTS.items():
        if _current(client, name, label) == text:
            continue
        changed.append(name)
        if not dry_run:
            client.create_prompt(
                name=name, prompt=text, type="text", labels=[label],
                commit_message="Synced from the Resolve repo",
            )
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()
    if not settings.langfuse_enabled:
        print("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY first.", file=sys.stderr)
        return 1
    from resolve.observability import langfuse_client

    client = langfuse_client()
    changed = sync(client, settings.prompt_label, args.dry_run)
    verb = "Would push" if args.dry_run else "Pushed"
    print(f"{verb} {len(changed)} of {len(LOCAL_PROMPTS)} prompts: {', '.join(changed) or '-'}")
    client.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
