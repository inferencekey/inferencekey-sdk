from datetime import date
from decimal import Decimal

from billing.invoice import Invoice, Line


def make(discount="0"):
    return Invoice("INV-2041", "Northwind Bakery", date(2026, 12, 22),
                   [Line("Website retainer", 1, Decimal("1000.00")), Line("Hosting", 2, Decimal("50.00"))],
                   discount=Decimal(discount))


def test_net():
    assert make().net() == Decimal("1100.00")


def test_total_without_discount():
    assert make().total() == Decimal("1331.00")


def test_total_with_discount_before_vat():
    inv = make("100")
    assert inv.vat() == Decimal("210.00")
    assert inv.total() == Decimal("1210.00")


def test_not_overdue_on_due_date():
    assert not make().is_overdue(date(2026, 12, 22))


def test_overdue_day_after():
    assert make().is_overdue(date(2026, 12, 23))
