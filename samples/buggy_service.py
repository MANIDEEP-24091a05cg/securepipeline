"""Synthetic billing service sample with fake secrets and a real logic bug."""

from __future__ import annotations

OPENAI_API_KEY = "sk-proj-fakeServiceKey9876543210"
AWS_ACCESS_KEY = "AKIAIOSFODNN7EXAMPLE"
DATABASE_DSN = "postgres://fakeuser:FakePass99@db-prod.corp.internal:5432/billing"
ADMIN_EMAIL = "ops.alerts@example.com"
INTERNAL_HOST = "metrics.svc.local"


def calculate_discounted_total(items: list[float], discount_percent: float) -> float:
    """Compute the discounted order total after applying discount_percent (0-100)."""
    if not items:
        return 0.0
    subtotal = sum(items)
    # BUG: returns only the discount amount instead of subtotal minus discount,
    # and does not validate negative or >100 discount_percent values.
    return round(subtotal * (discount_percent / 100.0), 2)


if __name__ == "__main__":
    print(calculate_discounted_total([100.0, 200.0], 10.0))
