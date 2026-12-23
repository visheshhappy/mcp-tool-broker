"""
Validators from the Guardrails AI Hub, off unless .env names them. They use
downloaded models: installing them needs internet and a Hub token (README,
"Guardrails"), and each one adds time to every question.
"""

import importlib
from abc import abstractmethod
from typing import Any

from mcp_broker.guardrails.base import Check, Finding, Stage, register
from mcp_broker.settings import Settings

VALID_TOPICS = [
    "industrial machines",
    "machine telemetry",
    "machine monitoring",
    "machine sensors",
    "machine parameters",
    "machine health",
    "machine risk",
    "machine anomalies",
    "machine alarms",
    "predictive maintenance",
    "industrial sites, zones, lines and cells",
    "Factigent users, roles, permissions, groups and organizations",
    "Factigent connections, dataflows and business APIs",
]
INVALID_TOPICS = [
    "politics",
    "general knowledge",
    "weather",
    "sports",
    "movies",
    "entertainment",
    "celebrity news",
    "unrelated geography",
    "unrelated programming",
    "personal advice",
]


class HubCheck(Check):
    stages = frozenset({"input", "output"})
    module: str
    message: str

    def __init__(self, settings: Settings) -> None:
        try:
            from guardrails import Guard, OnFailAction
            from guardrails import settings as guard_settings

            validators = importlib.import_module(f"guardrails_ai.{self.module}")
        except ImportError as exc:
            raise RuntimeError(
                f"The {self.name} guardrail needs a Guardrails Hub validator "
                "that isn't installed. See README, 'Guardrails'."
            ) from exc
        guard_settings.disable_tracing = True
        self.guard = Guard().use(self.validator(validators, OnFailAction.EXCEPTION))

    @abstractmethod
    def validator(self, validators: Any, on_fail: Any) -> Any: ...

    def run(self, text: str, stage: Stage) -> Finding | None:
        from guardrails.errors import ValidationError

        try:
            self.guard.validate(text)
        except ValidationError:
            return Finding(message=self.message)
        return None


@register
class HubToxicLanguage(HubCheck):
    name = "hub_toxic_language"
    module = "toxic_language"
    message = "This was blocked by the content-safety policy."

    def validator(self, validators: Any, on_fail: Any) -> Any:
        return validators.ToxicLanguage(
            threshold=0.5, validation_method="full", on_fail=on_fail
        )


@register
class HubJailbreak(HubCheck):
    name = "hub_jailbreak"
    stages = frozenset({"input"})
    module = "detect_jailbreak"
    message = "This request appears to be attempting to bypass the assistant's rules."

    def validator(self, validators: Any, on_fail: Any) -> Any:
        return validators.DetectJailbreak(threshold=0.9, device="cpu", on_fail=on_fail)


@register
class HubTopic(HubCheck):
    name = "hub_topic"
    stages = frozenset({"input"})
    module = "restricttotopic"
    message = "I can only answer questions about Factigent and machine data."

    def validator(self, validators: Any, on_fail: Any) -> Any:
        return validators.RestrictToTopic(
            valid_topics=VALID_TOPICS,
            invalid_topics=INVALID_TOPICS,
            disable_classifier=False,
            disable_llm=True,
            device=-1,
            on_fail=on_fail,
        )
