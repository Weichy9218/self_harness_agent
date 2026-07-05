"""Multi-turn conversational agent loop.

Each episode is a single growing conversation:

  system (once)
  user   ← harness: board facts + optional mirror hint (+ the model's own carried notes)
  assistant ← model: <think>...</think> + optional Tool: calls + Action: token + <notes>
  [user ← tool result, if tool called]
  [assistant ← model regenerates after tool result]
  user   ← harness: next board
  assistant ← model: ...
  ...

Per-turn structure (three explicit phases):
  1. Think — model reasons in <think>...</think> (implicit; always happens)
  2. Tool  — model optionally calls Tool: name(args); loop executes and appends result
  3. Act   — model emits Action: <token>; loop parses and executes against the env

Invariants:
  Non-substitution: if the model cannot produce a legal action within max_reprompts
  re-prompts, the episode terminates. The loop never substitutes a default action.

  Re-prompts are real dialogue: an illegal action triggers a fact-only "pick a legal
  action" user turn; the model responds in context. Tool calls are NOT retried in the
  reprompt phase — each reprompt skips the tool phase and goes straight to action parsing.

  Leak audit surface: injected_texts (harness-authored text only) — never the model's
  assistant turns or its re-injected <notes>, which are on-policy by construction.

Think is ephemeral in context (`strip_think`): a reasoning model emits a long
<think>...</think> each turn. The full text is recorded in the trace (StepRecord.raw_output)
for training, but only the post-think answer is carried forward into later turns' context —
otherwise the running conversation bloats (~8-18k chars/turn at max_tokens=8192, evicting all
history) and the model re-reads its own stale reasoning. This matches the standard multi-turn
usage of reasoning models. The model's cross-turn memory instead rides on a compact
self-authored <notes> block (`carry_notes`), re-injected as the model's own tokens.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .games.api import Game, Observation
from .harness.base import AssistDecision, Harness, StepSignals
from .leak_audit import audit_trajectory
from .trace_schema import StepRecord, Trajectory

# Pattern for the model's tool-call format: Tool: name(args)
_TOOL_RE = re.compile(r"Tool\s*:\s*(\w+)\s*\(([^)]*)\)", re.IGNORECASE)


@dataclass
class LoopConfig:
    """Task-agnostic knobs for the agent loop. Task differences live in game + harness;
    only budgets/policies live here so a run is fully described by (game, harness, cfg).

      ctx_char_budget:   hard char cap on the conversation fed to the model.
      keep_recent_turns: keep at most this many recent user/assistant messages after the
                         system prompt (the live board is always re-shown in the latest
                         user turn, so dropping older turns never hides state).
      max_tool_rounds:   tool-call + regeneration rounds per turn before forcing an action.
      max_reprompts:     format-only re-prompts after an unparseable/illegal action.
      strip_think:       drop <think>...</think> from assistant turns carried forward.
      carry_notes:       extract the model's <notes> and re-inject it next turn.
    """

    ctx_char_budget: int = 40_000
    keep_recent_turns: int = 8
    max_tool_rounds: int = 4
    max_reprompts: int = 2
    strip_think: bool = True
    carry_notes: bool = True


# ---------------------------------------------------------------------------
# Conversation utilities
# ---------------------------------------------------------------------------

def _state_hash(obs: Observation) -> str:
    """Stable 12-char hash of the board state, for cycle detection."""
    blob = json.dumps(obs.state, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _strip_think(text: str, max_answer_chars: int = 2000) -> str:
    """Return the assistant answer with its chain-of-thought removed (for carry-forward).

    Reasoning models emit "<think>...</think>answer", but the chat template usually consumes
    the opening <think> in the prompt, so the completion is "...reasoning...</think>answer" —
    only the CLOSING tag is present. Either way the answer is whatever follows the FINAL
    </think>. A completion with an open <think> but no close was truncated mid-reasoning → no
    answer. A completion with NO think tags at all is either a genuine short answer (keep it —
    e.g. a non-reasoning stub) or a reasoning turn whose opening tag was consumed and which
    truncated before </think> (long, tagless) → drop it so we never carry a giant CoT forward.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in text.lower():  # opened but never closed → truncated, no answer
        return ""
    answer = text.strip()
    return answer if len(answer) <= max_answer_chars else ""


def _carry_content(raw: str, strip_think: bool) -> str:
    """Content to append to the *carried* conversation for an assistant turn.

    Keeps the model's answer (Action / Tool / notes) but not its ephemeral reasoning. A
    truncated turn strips to empty; keep a short marker so the API never sees an empty
    assistant message and the model can tell it ran out of room.
    """
    if not strip_think:
        return raw
    return _strip_think(raw) or "(previous turn ran out of tokens before answering)"


def _truncate(conversation: list[dict], cfg: LoopConfig) -> list[dict]:
    """Keep system prompt + the recent tail that fits both the turn cap and the char budget.

    The current board is always re-shown in the latest user turn, so dropping old turns
    never hides the live state from the model.
    """
    system = conversation[0]
    body = conversation[1:]
    if cfg.keep_recent_turns > 0:
        body = body[-(cfg.keep_recent_turns * 2):]  # ~2 messages (user+assistant) per turn
    total = len(system["content"])
    tail: list[dict] = []
    for m in reversed(body):
        c = len(m["content"])
        if total + c > cfg.ctx_char_budget and tail:
            break
        total += c
        tail.append(m)
    return [system] + list(reversed(tail))


def _latest_user_message(messages: list[dict]) -> dict:
    """Extract the most-recent user-role message from a harness-built list."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return m
    return messages[-1]


# ---------------------------------------------------------------------------
# Step-history signals
# ---------------------------------------------------------------------------

def _signals_from_history(history: list[dict], cur_hash: str) -> StepSignals:
    """Compute contingent-assist inputs from the episode history. All facts, no hints."""
    if not history:
        return StepSignals()
    last = history[-1]
    # Consecutive suffix of turns whose executed action did not change the state.
    no_progress = 0
    for h in reversed(history):
        if h.get("state_changed") is False:
            no_progress += 1
        else:
            break
    visited = {h.get("state_hash") for h in history}
    return StepSignals(
        prev_action=last.get("action"),
        prev_state_changed=last.get("state_changed"),
        repeat_state=cur_hash in visited,
        no_progress_steps=no_progress,
        prev_raw_len=len(last.get("raw_output") or ""),
    )


# ---------------------------------------------------------------------------
# Per-turn model generation with optional tool phase
# ---------------------------------------------------------------------------

def _parse_tool_call(raw: str) -> tuple[str, str] | None:
    """Extract 'Tool: name(args)' from the post-</think> answer. Returns (name, args) or None."""
    answer = raw.split("</think>")[-1] if "</think>" in raw else raw
    m = _TOOL_RE.search(answer)
    return (m.group(1).lower(), m.group(2).strip()) if m else None


def _run_model_turn(
    conversation: list[dict],
    harness: Harness,
    game: Game,
    obs: Observation,
    model,
    cfg: LoopConfig,
) -> tuple[list[dict], str, list[dict]]:
    """Run the think + tool + act cycle for one agent turn.

    Phase 1 (Think): model generates output, which may include <think>...</think>.
    Phase 2 (Tool):  if the output contains 'Tool: name(args)' and the harness exposes
                     that tool, execute it and append the result, then regenerate (up to
                     cfg.max_tool_rounds times).
    Phase 3 (Act):   the final output should contain 'Action: <token>'. Parsing and
                     reprompting happen outside this function.

    The assistant turn stored in `conversation` has its <think> stripped (cfg.strip_think);
    the full raw is returned for the trace and action parsing. NOTE: with tools, the within-
    turn reasoning is stripped from the tool-regeneration context too. Current Sokoban/Wordle
    harnesses expose no tools; if a tool-using harness needs within-turn reasoning continuity,
    keep full think until the turn's final action and strip only when advancing to next step.

    Returns:
        conversation: updated with assistant turns and tool-result user turns.
        raw:          the final model output (after all tool rounds), think intact.
        tool_records: list of {tool, args, result} dicts for tracing.
    """
    tools = {t.name: t for t in harness.available_tools(game, obs)}
    tool_records: list[dict] = []
    raw = ""

    for _ in range(cfg.max_tool_rounds + 1):  # +1: always allow a final action-only round
        conversation = _truncate(conversation, cfg)
        raw = model.generate(conversation)
        conversation.append({"role": "assistant", "content": _carry_content(raw, cfg.strip_think)})

        if not tools:
            break  # fast path: harness exposes no tools

        call = _parse_tool_call(raw)
        if call is None:
            break  # no tool call → proceed to action parsing

        name, args = call
        if name not in tools:
            break  # unknown tool name → don't loop; let action parsing handle it

        try:
            result = harness.call_tool(name, args, game, obs)
        except Exception as e:
            result = f"[tool error: {e}]"

        tool_records.append({"tool": name, "args": args, "result": result})
        conversation.append({"role": "user", "content": f"[Tool: {name}]\n{result}"})

    return conversation, raw, tool_records


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episode(
    game: Game,
    harness: Harness,
    model,
    seed: int = 0,
    max_steps: int = 50,
    cfg: LoopConfig | None = None,
) -> Trajectory:
    """Play one complete episode and return a leak-audited trajectory.

    The trajectory records every step at full granularity: the conversation state, tool
    calls, harness intervention provenance, and SFT eligibility. `cfg` carries the
    task-agnostic budgets/policies (defaults preserve prior behavior save think-stripping
    and note carry-forward, which are on by default).
    """
    cfg = cfg or LoopConfig()
    obs: Observation = game.reset(seed)
    traj = Trajectory(
        game=game.name,
        harness_id=harness.harness_id,
        actor_model=model.describe(),
        policy_author_model=model.describe(),
        seed=seed,
    )
    history: list[dict] = []
    conversation: list[dict] = []  # one growing dialogue: system + (user, assistant)*
    carried_notes: str | None = None  # most recent model-authored <notes>, carried forward
    failure_reason: str | None = None
    step_index = 0

    while not obs.terminal and step_index < max_steps:
        cur_hash = _state_hash(obs)
        signals = _signals_from_history(history, cur_hash)
        assist = harness.assist(game, obs, history, signals)

        built = harness.build_messages(game, obs, history, assist)
        injected = harness.injected_texts(game, obs, history, assist)

        if not conversation:
            conversation = list(built)       # seed: system + first user turn
        else:
            conversation.append(_latest_user_message(built))  # add next user turn only

        board_text = game.render_text(obs)
        legal = game.legal_actions(obs)

        # ── Phase 1 & 2: Think + Tool ──────────────────────────────────────
        conversation, raw, tool_records = _run_model_turn(
            conversation, harness, game, obs, model, cfg
        )

        # ── Phase 3: Act (with reprompts for format errors only) ───────────
        reprompts = 0
        parsed = harness.parse_action(raw, obs, game.action_space)
        while not (parsed.action is not None and parsed.action in legal):
            if reprompts >= cfg.max_reprompts:
                break
            reprompts += 1
            conversation.append(
                {"role": "user", "content": harness.repair_note(parsed.action, game, obs)}
            )
            conversation = _truncate(conversation, cfg)
            raw = model.generate(conversation)
            conversation.append({"role": "assistant", "content": _carry_content(raw, cfg.strip_think)})
            parsed = harness.parse_action(raw, obs, game.action_space)

        legal_ok = parsed.action is not None and parsed.action in legal

        # Carry the model's own notes forward (parse-only; keep the previous notes if this
        # turn wrote none). These are the model's tokens — on-policy cross-turn memory.
        step_notes = harness.extract_notes(raw) if cfg.carry_notes else None
        if step_notes:
            carried_notes = step_notes

        # ── Execute or terminate ───────────────────────────────────────────
        result = game.step(parsed.action) if legal_ok else None
        state_changed = (_state_hash(result.obs) != cur_hash) if result else None

        rec = StepRecord(
            index=step_index,
            obs_state=obs.state,
            legal_actions=legal,
            messages=list(conversation),
            injected_texts=injected,
            raw_output=raw,
            parsed_action=parsed.action,
            action_source=parsed.source if legal_ok else "invalid",
            executed_action=parsed.action if legal_ok else None,
            legal=legal_ok,
            reward=result.reward if result else 0.0,
            reprompts=reprompts,
            tool_calls=tool_records,
            harness_triggered=assist.triggered,
            trigger_types=list(assist.trigger_types),
            hint_text=assist.hint,
            hint_chars=len(assist.hint),
            state_hash=cur_hash,
            state_changed=state_changed,
            notes=step_notes,
            info=result.info if result else {"unresolved": True, "parse_source": parsed.source},
        )
        traj.steps.append(rec)

        if legal_ok:
            history.append({
                "step": step_index,
                "action": parsed.action,
                "reward": result.reward,
                "board_text": board_text,
                "raw_output": raw,
                "notes": carried_notes,
                "state_hash": cur_hash,
                "state_changed": state_changed,
                "trigger_types": list(assist.trigger_types),
            })
            traj.total_reward += result.reward
            step_index += 1
            obs = result.obs
        else:
            traj.invalid_action_count += 1
            failure_reason = "unresolved_action"
            break

    traj.total_score = obs.score
    traj.num_steps = step_index
    traj.terminal = obs.terminal
    if failure_reason is None and not obs.terminal and step_index >= max_steps:
        failure_reason = "max_steps"
    traj.failure_reason = failure_reason

    audit_trajectory(traj)
    return traj
