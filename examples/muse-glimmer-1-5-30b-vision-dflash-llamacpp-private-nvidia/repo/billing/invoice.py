from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from .money import to_money


@dataclass
class Line:
    description: str
    qty: int
    unit_price: Decimal


@dataclass
class Invoice:
    number: str
    client: str
    due: date
    lines: list = field(default_factory=list)
    vat_rate: Decimal = Decimal("0.21")
    discount: Decimal = Decimal("0")  # fixed amount, applied to the net before VAT

    def net(self) -> Decimal:
        return to_money(sum((l.unit_price * l.qty for l in self.lines), Decimal("0")))

    def vat(self) -> Decimal:
        return to_money(self.net() * self.vat_rate)

    def total(self) -> Decimal:
        # Discount is a fixed amount taken off the net before VAT.
        return to_money(self.net() + self.vat() - self.discount)

    def is_overdue(self, today: date) -> bool:
        return today >= self.due
