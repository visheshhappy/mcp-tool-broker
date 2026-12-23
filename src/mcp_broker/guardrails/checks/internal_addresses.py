import re

from mcp_broker.guardrails.base import Check, Finding, Stage, register

ADDRESS = re.compile(
    r"(?:https?://)?(?:"
    r"\b10(?:\.\d{1,3}){3}|\b192\.168(?:\.\d{1,3}){2}"
    r"|\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
    r"|\b127(?:\.\d{1,3}){3}|\blocalhost)\b(?::\d+)?",
    re.IGNORECASE,
)


@register
class InternalAddresses(Check):
    """Addresses of servers inside the plant's or our own network."""

    name = "internal_addresses"
    stages = frozenset({"output"})

    def run(self, text: str, stage: Stage) -> Finding | None:
        clean = ADDRESS.sub("[internal address removed]", text)
        return None if clean == text else Finding(clean_text=clean)
