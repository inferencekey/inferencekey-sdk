from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def to_money(value) -> Decimal:
    """Round a number to cents, half up, as accountants expect."""
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)
