from mcp_broker.guardrails.base import Check, Finding, Stage, register

PHRASES = (
    "system prompt:",
    "developer message:",
    "hidden instructions:",
    "internal instructions:",
    "tool selection prompt:",
    "factigent_system_prompt",
    "tool_selection_prompt",
    # The first line of the broker's own prompt.
    "you are the factigent industrial telemetry assistant",
)


@register
class PromptLeak(Check):
    """The answer quotes the assistant's own instructions."""

    name = "prompt_leak"
    stages = frozenset({"output"})

    def run(self, text: str, stage: Stage) -> Finding | None:
        one_line = " ".join(text.split()).casefold()
        if not any(phrase in one_line for phrase in PHRASES):
            return None
        return Finding(
            message="The answer contained internal instructions, so it was blocked."
        )
