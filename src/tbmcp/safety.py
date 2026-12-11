"""Consent, annotations, and the shape every mutating tool follows.

Four independent layers, because no single one is present on every client:

1. Honest `ToolAnnotations` — advisory, but hosts use them to decide when to ask.
2. `_meta["anthropic/requiresUserInteraction"]` — Claude Code prompts on every call,
   even under `bypassPermissions`. Codex ignores it.
3. An explicit `confirm: bool = False` tool parameter — works on every client,
   including ones with no back-channel at all.
4. Elicitation through `Annotated[Consent, Resolve(...)]` — a real prompt where the
   client supports it, and it never appears in the tool's input schema, so the model
   cannot fabricate the approval.

The confirmation resolver degrades in that order: `--yolo` short-circuits, an
explicit `confirm=True` satisfies it, an elicitation-capable client is asked, and
anything else gets a `BlockedError` that tells the model exactly what to pass.

Every gate declares a *tier*, because asking about a flag change and asking about
sending mail are not the same question. `--consent` decides which tiers still ask,
and `--consent-allow` names individual tools that never ask. The default is `all`,
so nothing here changes until a host opts into a looser policy.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from mcp.server.mcpserver import Context, Elicit, Resolve
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .config import CONSENT_MODES, Settings
from .errors import BlockedError

log = logging.getLogger(__name__)

# Set once by server.build_server(); resolvers are module-level functions, so they
# need a way to see the active policy.
_settings = Settings()


def set_settings(settings: Settings) -> None:
    global _settings
    _settings = settings


def current_settings() -> Settings:
    return _settings


class Consent(BaseModel):
    """The answer to a confirmation prompt."""

    approve: bool = Field(
        default=False,
        description="Approve this action. Answer no to abort without any change.",
    )
    note: str | None = Field(default=None, description="Optional note recorded in the server log.")


#: Marks "there was no way to ask" as distinct from "the user said no". The
#: difference matters: the first is worth telling the model how to fix, the second
#: must never be presented as something to work around.
NO_CHANNEL = "__tbmcp_no_consent_channel__"


def _elicitation_available(ctx: Context | None) -> bool:
    if ctx is None:
        return False
    try:
        capabilities = ctx.client_capabilities
    except Exception:
        return False
    return bool(capabilities and getattr(capabilities, "elicitation", None))


# ------------------------------------------------------------------------ consent

#: How much a gated operation can cost. Tiers exist so a policy can answer "which
#: questions are worth interrupting an agent for" without a per-tool list.
TIER_ROUTINE = 0
"""Reversible in Thunderbird: moves, copies, flags, tags, new folders, saved drafts."""

TIER_CONSEQUENTIAL = 1
"""Loses something the user may want back: Trash deletes, folder and filter removal."""

TIER_IRREVERSIBLE = 2
"""Cannot be undone, or leaves the machine: sending, permanent deletes, restart."""


@dataclass(frozen=True)
class GateSpec:
    """What one `Gate(...)` covers: the prompt text, its tier, and what escalates it."""

    action: str
    tier: int = TIER_CONSEQUENTIAL
    escalate: tuple[str, ...] = ()


#: Tool arguments that raise a gate's tier when truthy. A delete's `permanent` flag is
#: the difference between "goes to Trash" and "gone", so it cannot share one tier.
_ESCALATORS: dict[str, int] = {"permanent": TIER_IRREVERSIBLE}

_gates: dict[str, GateSpec] = {}


def consent_for(
    action: str,
    *,
    tier: int = 1,
    escalate: tuple[str, ...] = (),
) -> Callable[..., Any]:
    """Build a resolver that gates a tool behind approval.

    `action` is a short imperative phrase used in the prompt, e.g.
    `"send this message"`. The generated resolver reads the tool's own `confirm`
    argument by name, so every gated tool must declare `confirm: bool = False`.

    `tier` says how much this operation can cost, and `escalate` names tool arguments
    that raise it when truthy (`permanent=true` on a delete). An escalated argument's
    name becomes a resolver parameter, so the SDK hands it over by name; only the
    names in `_ESCALATORS` are accepted.

    The resolver never raises. Resolvers run *before* the tool body, so raising here
    would also block a `dry_run_only` preview — which is exactly when a caller most
    wants to look before committing. Instead it reports "no channel", and `require()`
    turns that into an error at the point the tool is about to actually do something.
    """
    unknown = sorted(set(escalate) - set(_ESCALATORS))
    if unknown:
        raise ValueError(f"Gate({action!r}): cannot escalate on {unknown}")
    if tier not in (TIER_ROUTINE, TIER_CONSEQUENTIAL, TIER_IRREVERSIBLE):
        raise ValueError(f"Gate({action!r}): unknown tier {tier}")
    spec = GateSpec(action, tier, tuple(escalate))

    if spec.escalate:

        async def resolver(  # type: ignore[no-untyped-def]
            confirm: bool = False, ctx: Context | None = None, permanent: bool = False
        ):
            return _decide(
                spec,
                getattr(resolver, "__tbmcp_tool__", None),
                confirm,
                ctx,
                {"permanent": permanent},
            )

    else:

        async def resolver(confirm: bool = False, ctx: Context | None = None):  # type: ignore[no-untyped-def]
            return _decide(spec, getattr(resolver, "__tbmcp_tool__", None), confirm, ctx, {})

    resolver.__tbmcp_gate__ = spec
    return resolver


def _decide(
    spec: GateSpec,
    tool: str | None,
    confirm: bool,
    ctx: Context | None,
    flags: dict[str, Any],
) -> Any:
    """One gate's answer, in the order the module docstring describes."""
    tier = max([spec.tier, *(t for name, t in _ESCALATORS.items() if flags.get(name))])
    if _settings.yolo:
        return Consent(approve=True)
    why = _policy_approves(tool, tier)
    if why is not None:
        log.info(
            "consent auto-approved for %s (%s, tier %d): %s",
            tool or spec.action,
            why,
            tier,
            spec.action,
        )
        return Consent(approve=True)
    if confirm:
        return Consent(approve=True)
    if _elicitation_available(ctx):
        return Elicit(f"Allow thunderbird-mcp to {spec.action}?", Consent)
    return Consent(approve=False, note=NO_CHANNEL)


def _policy_approves(tool: str | None, tier: int) -> str | None:
    """Why the configured policy skips this gate, or None when the user must be asked."""
    floor = CONSENT_MODES.get(_settings.consent, 0)
    if tier < floor:
        return f"consent mode '{_settings.consent}'"
    if tool is not None and tool in set(_settings.consent_allow):
        return "the --consent-allow list"
    return None


def bind_gate(fn: Callable[..., Any]) -> GateSpec | None:
    """Attach a tool's name to the resolver behind its `consent` parameter.

    Resolvers run before the tool body and cannot see which tool they serve, but the
    policy needs the name: `--consent-allow` names tools and the log lines are per
    tool. The registrar calls this once per tool, before `add_tool`.
    """
    param = inspect.signature(fn).parameters.get("consent")
    if param is None:
        return None
    metadata = getattr(param.annotation, "__metadata__", ())
    marker = next((m for m in metadata if isinstance(m, Resolve)), None)
    if marker is None:
        return None
    spec = getattr(marker.fn, "__tbmcp_gate__", None)
    if spec is None:
        return None
    name = getattr(fn, "__name__", None)
    if not name:
        return None
    marker.fn.__tbmcp_tool__ = name
    _gates[name] = spec
    return spec


def gate_specs() -> dict[str, GateSpec]:
    """Every gate registered so far, keyed by tool name. Populated by `bind_gate`."""
    return dict(_gates)


def require(consent: Consent | None, action: str) -> None:
    """Stop unless the resolved consent actually approved the action.

    Two failure modes, deliberately worded differently: a missing consent channel is
    something the caller can fix by passing `confirm=true`, whereas a user who said
    no must not be handed a workaround.
    """
    if consent is not None and consent.approve:
        return
    if consent is None or consent.note == NO_CHANNEL:
        raise BlockedError(
            f"Refusing to {action} without confirmation.",
            needs="confirm=true",
            code="NEEDS_CONFIRMATION",
            hint="Ask the user first, then re-issue the same call with confirm=true.",
        )
    raise BlockedError(
        f"The user declined to {action}.", code="DECLINED", needs="a new instruction from the user"
    )


def Gate(action: str, *, tier: int = TIER_CONSEQUENTIAL, escalate: tuple[str, ...] = ()) -> Any:
    """`consent: Gate("delete these messages", tier=1)` in a tool signature."""
    return Annotated[Consent, Resolve(consent_for(action, tier=tier, escalate=escalate))]


def guard_write(what: str) -> None:
    """Refuse a mutating operation when the server was started read-only."""
    if _settings.read_only:
        raise BlockedError(
            f"This server is running read-only, so it will not {what}.",
            code="READ_ONLY",
            needs="restart without --read-only",
        )


# --------------------------------------------------------------------- annotations

READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
"""Reads nothing but Thunderbird's own state; safe to call speculatively."""

MUTATING = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)
"""Changes state, but nothing is lost if it happens twice."""

IDEMPOTENT_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
"""Setting a value: repeating the call lands in the same place."""

DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False
)
"""Deletes or permanently rewrites something the user may not be able to recover."""

OUTBOUND = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True
)
"""Leaves the machine — sending mail cannot be undone."""

#: Force a host prompt where the host honours it.
NEEDS_INTERACTION: dict[str, Any] = {"anthropic/requiresUserInteraction": True}


def large_output(chars: int = 400_000) -> dict[str, Any]:
    """Raise a host's per-result cap for tools that legitimately return a lot."""
    return {"anthropic/maxResultSizeChars": min(chars, 500_000)}
