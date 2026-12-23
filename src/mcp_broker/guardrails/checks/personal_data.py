"""Email addresses, phone numbers, payment cards and Indian PAN numbers."""

import re

from mcp_broker.guardrails.base import Check, Finding, Stage, register

MASK = "[personal data removed]"

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# +<country code> numbers, or 10-digit Indian mobiles written on their own.
# Timestamps, readings and ids must not match.
PHONE = re.compile(
    r"(?<![\w.+-])(?:\+\d{1,3}[ -]?(?:\d[ -]?){7,11}\d|[6-9]\d{4}[ -]?\d{5})(?![\w-]|\.\d)"
)
CARD = re.compile(r"(?<![\w.-])(?:\d[ -]?){12,18}\d(?![\w-]|\.\d)")
PAN = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")


def _is_card(text: str) -> bool:
    digits = [int(char) for char in text if char.isdigit()]
    # Card networks start with 2-6; the last digit is a checksum (Luhn).
    if digits[0] not in range(2, 7):
        return False
    doubled = [sum(divmod(digit * 2, 10)) for digit in digits[-2::-2]]
    return (sum(digits[-1::-2]) + sum(doubled)) % 10 == 0


@register
class PersonalData(Check):
    name = "personal_data"
    stages = frozenset({"input", "tool_result", "output"})

    def run(self, text: str, stage: Stage) -> Finding | None:
        clean = CARD.sub(
            lambda match: MASK if _is_card(match[0]) else match[0], text
        )
        for pattern in (EMAIL, PHONE, PAN):
            clean = pattern.sub(MASK, clean)
        if clean == text:
            return None
        if stage == "input":
            return Finding(
                message=(
                    "Please remove personal data, such as an email address, "
                    "phone or card number, and ask again."
                )
            )
        return Finding(clean_text=clean)
