"""Demo customers for the fictional company. Dates are relative to "now", so the 14-day
refund window behaves the same whenever the demo is seeded."""

from datetime import UTC, datetime, timedelta

from resolve.accounts.models import Customer, Order, Subscription


def seed_records(now: datetime | None = None) -> tuple[list[Customer], list[Subscription], list[Order]]:
    now = now or datetime.now(UTC)
    today = now.date()

    def ago(days: int, hours: int = 0) -> datetime:
        return now - timedelta(days=days, hours=hours)

    customers = [
        Customer("C-1001", "Ava Patel", "ava@acme.test"),
        Customer("C-1002", "Ben Okafor", "ben@brightlabs.test"),
        Customer("C-1003", "Chen Wei", "chen@harbor.test"),
        Customer("C-1004", "Dana Kim", "dana@pixelforge.test"),
        Customer("C-1005", "Eli Moreno", "eli@northstar.test"),
        Customer("C-1006", "Fatima Noor", "fatima@studio.test"),
        Customer("C-1007", "Gus Ortega", "gus@smallco.test"),
        Customer("C-1008", "Hana Sato", "hana@lumen.test"),
    ]
    subscriptions = [
        Subscription("S-2001", "C-1001", "team", "yearly", "active", 18,
                     today - timedelta(days=6), today + timedelta(days=359)),
        Subscription("S-2002", "C-1002", "pro", "monthly", "active", 4,
                     today - timedelta(days=70), today + timedelta(days=20)),
        Subscription("S-2003", "C-1003", "business", "yearly", "past_due", 60,
                     today - timedelta(days=367), today - timedelta(days=2)),
        Subscription("S-2004", "C-1004", "pro", "yearly", "active", 7,
                     today - timedelta(days=30), today + timedelta(days=335)),
        Subscription("S-2005", "C-1005", "pro", "yearly", "active", 9,
                     today - timedelta(days=3), today + timedelta(days=362)),
        Subscription("S-2006", "C-1006", "pro", "monthly", "active", 2,
                     today - timedelta(days=2), today + timedelta(days=28)),
        Subscription("S-2007", "C-1007", "free", "monthly", "active", 2,
                     today - timedelta(days=90), None),
        Subscription("S-2008", "C-1008", "team", "monthly", "active", 21,
                     today - timedelta(days=35), today + timedelta(days=25)),
    ]
    orders = [
        Order("NW-1001", "C-1001", "Team (yearly)", "yearly", 48000, "paid", ago(6)),
        Order("NW-1002", "C-1002", "Pro (monthly)", "monthly", 2900, "refunded", ago(40)),
        Order("NW-1003", "C-1003", "Business (yearly)", "yearly", 120000, "payment_failed", ago(2)),
        Order("NW-1004", "C-1002", "Pro (monthly)", "monthly", 2900, "paid", ago(10)),
        Order("NW-1005", "C-1004", "Pro (yearly)", "yearly", 29000, "paid", ago(30)),
        Order("NW-1006", "C-1005", "Pro (yearly)", "yearly", 29000, "paid", ago(3)),
        Order("NW-1007", "C-1005", "Pro (yearly)", "yearly", 29000, "paid", ago(3, hours=-1)),
        Order("NW-1008", "C-1006", "Pro (monthly)", "monthly", 2900, "paid", ago(2)),
        Order("NW-1009", "C-1008", "Team (monthly)", "monthly", 4800, "paid", ago(5)),
        Order("NW-1010", "C-1008", "Team (monthly)", "monthly", 4800, "paid", ago(35)),
        Order("NW-1011", "C-1002", "Pro (monthly)", "monthly", 2900, "paid", ago(10, hours=-2)),
    ]
    return customers, subscriptions, orders
