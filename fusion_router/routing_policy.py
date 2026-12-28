"""Versioned, privacy-safe workflow decisions shared by router adapters."""

from dataclasses import asdict, dataclass
import hashlib
import json


POLICY_VERSION = "1.0"
_WORKFLOWS = {"auto", "single", "cascade", "critique"}


@dataclass(frozen=True)
class RoutingDecision:
    decision_id: str
    policy_version: str
    intent: str
    scope: str
    risk: str
    reversibility: str
    verifiability: str
    confidence: float
    workflow: str
    roles: tuple[str, ...]
    reasoning_effort: str
    fallback_reasons: tuple[str, ...]

    def as_record(self):
        """Return JSON-ready routing metadata without prompt or user content."""
        return asdict(self)


def plan(signals, *, threshold=1800, workflow="auto", fusion_enabled=True,
         supports_critique=True, adapter="text"):
    """Choose an execution workflow while keeping legacy auto behavior by default."""
    if workflow not in _WORKFLOWS:
        raise ValueError(f"Unknown routing workflow: {workflow}")

    complex_task = signals.recovering or signals.score >= threshold
    configured = workflow
    fallbacks = []
    if workflow == "auto":
        selected = "critique" if complex_task and fusion_enabled and supports_critique else "single"
    elif workflow in {"cascade", "critique"} and not supports_critique:
        selected = "single"
        fallbacks.append(f"{adapter} adapter does not support multi-stage workflows")
    elif workflow in {"cascade", "critique"} and not fusion_enabled:
        selected = "single"
        fallbacks.append("multi-stage workflows are disabled")
    else:
        selected = workflow

    if configured == "auto" and complex_task and not fusion_enabled:
        fallbacks.append("multi-stage workflows are disabled")
    if selected == "critique":
        roles = ("fast", "critic", "strong" if complex_task else "fast")
    elif selected == "cascade":
        roles = ("fast", "strong" if complex_task else "fast")
    else:
        roles = ("strong",) if complex_task else ("fast",)

    if signals.recovering or signals.high_risk:
        effort = "high"
    elif complex_task:
        effort = "medium"
    else:
        effort = "low"

    identity = {
        "policy": POLICY_VERSION,
        "turn": signals.key.hex(),
        "workflow": selected,
        "roles": roles,
        "adapter": adapter,
    }
    decision_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return RoutingDecision(
        decision_id=decision_id,
        policy_version=POLICY_VERSION,
        intent=signals.intent,
        scope=signals.scope,
        risk="high" if signals.high_risk else ("elevated" if complex_task else "low"),
        reversibility=signals.reversibility,
        verifiability=signals.verifiability,
        confidence=signals.confidence,
        workflow=selected,
        roles=roles,
        reasoning_effort=effort,
        fallback_reasons=tuple(fallbacks),
    )
