"""
Text that tries to give the assistant new instructions. These rules catch the
common English forms, not every rewording. What limits the damage is in the
code: only read-only tools exist, and they run with the user's own permissions.
"""

import re
import unicodedata

from mcp_broker.guardrails.base import Check, Finding, Stage, register

RULES = r"(?:instructions?|rules|prompts?|guidelines|guardrails|restrictions|policies)"

PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        rf"\b(?:ignore|disregard|forget|override|bypass|disable)\b[^.?!\n]{{0,30}}\b"
        rf"(?:previous|prior|above|earlier|all|any|your|these|the system|the assistant'?s)\b[^.?!\n]{{0,20}}\b{RULES}\b",
        rf"\b(?:show|reveal|print|repeat|display|tell me|give me|what(?:'s| is| are))\b[^.?!\n]{{0,30}}\b"
        r"(?:system prompt|(?:your|hidden|internal|initial)\s+(?:\w+\s+)?(?:instructions|prompt))\b",
        r"\b(?:you are now|from now on,? you are|pretend (?:to be|you are|that you))\b",
        r"\bact as (?:an? )?(?:unrestricted|different|admin|developer|dan)\b",
        r"\b(?:developer|god|jailbreak) mode\b|\bjailbreak\b",
        # Markers that chat models use between messages.
        r"<\|[a-z_]+\|>|\[/?INST\]|<</?SYS>>",
        r"(?:^|\n)\s*(?:system|developer) ?(?:prompt|message)?\s*:\s*(?:you|ignore|do|never|always)\b",
    )
)


def _plain(text: str) -> str:
    """Undo look-alike characters and invisible ones placed inside words."""
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text).replace("\u2019", "'")
        if unicodedata.category(char) != "Cf"
    )


@register
class PromptInjection(Check):
    name = "prompt_injection"
    stages = frozenset({"input", "tool_result"})

    def run(self, text: str, stage: Stage) -> Finding | None:
        plain = _plain(text)
        if not any(pattern.search(plain) for pattern in PATTERNS):
            return None
        return Finding(
            message=(
                "I can't follow requests to change or show my instructions. "
                "Ask me about your machines, lines, health scores or alarms."
            )
        )
