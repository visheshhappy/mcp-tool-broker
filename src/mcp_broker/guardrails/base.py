from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, TypeVar

if TYPE_CHECKING:
    from mcp_broker.settings import Settings

# input: the question, before the LLM sees it or it is saved.
# tool_result: each text in an API result, before the LLM sees it.
# output: the answer, before the user sees it or it is saved.
Stage = Literal["input", "tool_result", "output"]


@dataclass(frozen=True)
class Finding:
    """
    What a check found. With clean_text set, the text goes on in that form;
    without it, the text is refused and message says why.
    """

    message: str = ""
    clean_text: str | None = None


class Check(ABC):
    name: ClassVar[str]
    stages: ClassVar[frozenset[Stage]]

    def __init__(self, settings: Settings) -> None:
        """Load what the check needs. Runs once, at startup."""

    @abstractmethod
    def run(self, text: str, stage: Stage) -> Finding | None:
        """Return None when the text is fine."""


REGISTRY: dict[str, type[Check]] = {}

CheckType = TypeVar("CheckType", bound=type[Check])


def register(check: CheckType) -> CheckType:
    if check.name in REGISTRY:
        raise RuntimeError(f"Two guardrail checks are named {check.name!r}.")
    REGISTRY[check.name] = check
    return check
