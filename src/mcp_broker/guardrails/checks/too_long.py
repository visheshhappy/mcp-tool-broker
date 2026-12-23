from mcp_broker.guardrails.base import Check, Finding, Stage, register
from mcp_broker.settings import Settings


@register
class TooLong(Check):
    """Long questions cost tokens and are where instructions get hidden."""

    name = "too_long"
    stages = frozenset({"input"})

    def __init__(self, settings: Settings) -> None:
        self.limit = settings.guardrails_max_question_chars

    def run(self, text: str, stage: Stage) -> Finding | None:
        if len(text) <= self.limit:
            return None
        return Finding(
            message=f"Please keep your question under {self.limit} characters."
        )
