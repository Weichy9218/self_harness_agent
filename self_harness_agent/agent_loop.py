"""Step-level agent loop — the minimal closed loop, now with persistent memory threading.

Per turn: the harness builds the prompt -> the model emits text -> the harness parses the
model's own action AND its own notes -> the env steps. The executed action is ALWAYS the
model's output. Two invariants:

  Non-substitution: if the model fails to produce a legal action within a small re-prompt
  budget, the episode TERMINATES. The loop never substitutes a legal/default/random action,
  because doing so would make the harness a hidden controller and contaminate the trajectory.

  Memory is the model's own: the loop carries `notes` across turns, but it only ever stores
  what `harness.extract_notes` lifted from the model's output. On a turn where the model
  wrote no notes, the PREVIOUS notes are carried forward unchanged — the loop never authors
  or edits notes. The per-turn `history` records (board_text, raw_output, notes, state_hash,
  state_changed) so a memory-using harness (H2) can replay recent turns and re-inject the
  latest notes, and a contingent harness (H3) can decide whether to "steady the bike" this
  turn; harnesses that ignore those keys (H0/H1) are unaffected.

Contingent assist: each turn the loop computes `StepSignals` (no-op / no-progress / runaway
facts about what just happened) and calls `harness.assist`, which returns an `AssistDecision`.
For constant-rail harnesses (H0/H1/H2) `assist` is a no-op, so their prompts are byte-for-byte
unchanged. H3 uses it to inject a fact-only nudge only when a signal fires. The decision is
recorded per step (`harness_triggered`/`trigger_types`/`hint_*`) so intervention rate is
measurable, and the re-prompt text itself is the harness's (`harness.repair_note`): the
default uses the static vocabulary; H3 lists the currently-legal subset (a fact, not a hint).
"""

from __future__ import annotations

import hashlib
import json

from .games.api import Game, Observation
from .harness.base import Harness, StepSignals
from .leak_audit import audit_trajectory
from .trace_schema import StepRecord, Trajectory


def _state_hash(obs: Observation) -> str:
    """Stable hash of the board facts, for no-op / cycle detection. Facts only."""
    blob = json.dumps(obs.state, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def _signals_from_history(history: list[dict], cur_hash: str) -> StepSignals:
    """Build the contingent-assist input from what already happened. All fields are facts;
    none is a recommendation. A constant-rail harness ignores them (its `assist` is a no-op).
    """
    if not history:
        return StepSignals()
    last = history[-1]
    # Trailing run of no-change moves (the model is stuck repeating an ineffective move).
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


def run_episode(
    game: Game,
    harness: Harness,
    model,
    seed: int = 0,
    max_steps: int = 50,
    max_reprompts: int = 2,
) -> Trajectory:
    obs: Observation = game.reset(seed)
    traj = Trajectory(
        game=game.name,
        harness_id=harness.harness_id,
        actor_model=model.describe(),
        policy_author_model=model.describe(),
        seed=seed,
    )
    history: list[dict] = []
    prev_notes: str | None = None  # the model's own notes, carried across turns
    failure_reason: str | None = None
    step_index = 0

    while not obs.terminal and step_index < max_steps:
        cur_hash = _state_hash(obs)
        # Contingent-assist decision: a fact-only nudge iff a failure signal already fired.
        # H0/H1/H2 return the default no-op decision, so their prompts are unchanged.
        signals = _signals_from_history(history, cur_hash)
        assist = harness.assist(game, obs, history, signals)

        messages = harness.build_messages(game, obs, history, assist)
        # Harness-authored text only (excludes model notes/assistant turns); audit surface.
        injected = harness.injected_texts(game, obs, history, assist)
        board_text = game.render_text(obs)
        legal = game.legal_actions(obs)
        reprompts = 0
        parsed = None
        raw = ""

        # Re-prompt only to fix format / illegal-action, never to suggest a move. The
        # re-prompt text is the harness's (default: static vocab; H3: current legal subset).
        while True:
            raw = model.generate(messages)
            parsed = harness.parse_action(raw, obs, game.action_space)
            if parsed.action is not None and parsed.action in legal:
                break
            if reprompts >= max_reprompts:
                break
            reprompts += 1
            messages = messages + [
                {"role": "user", "content": harness.repair_note(parsed.action, game, obs)}
            ]

        # Parse-only: lift the model's notes; carry previous notes forward if it wrote none.
        step_notes = harness.extract_notes(raw)
        if step_notes is None:
            step_notes = prev_notes

        legal_ok = parsed.action is not None and parsed.action in legal
        if legal_ok:
            result = game.step(parsed.action)
            state_changed = _state_hash(result.obs) != cur_hash
            rec = StepRecord(
                index=step_index,
                obs_state=obs.state,
                legal_actions=legal,
                messages=messages,
                injected_texts=injected,
                raw_output=raw,
                parsed_action=parsed.action,
                action_source=parsed.source,
                executed_action=parsed.action,
                legal=True,
                reward=result.reward,
                reprompts=reprompts,
                notes=step_notes,
                harness_triggered=assist.triggered,
                trigger_types=list(assist.trigger_types),
                hint_text=assist.hint,
                hint_chars=len(assist.hint),
                state_hash=cur_hash,
                state_changed=state_changed,
                info=result.info,
            )
            traj.steps.append(rec)
            history.append(
                {
                    "step": step_index,
                    "action": parsed.action,
                    "reward": result.reward,
                    "board_text": board_text,
                    "raw_output": raw,
                    "notes": step_notes,
                    "state_hash": cur_hash,
                    "state_changed": state_changed,
                }
            )
            traj.total_reward += result.reward
            prev_notes = step_notes
            step_index += 1
            obs = result.obs
        else:
            # No model-authored legal action available -> record and stop. No substitution.
            rec = StepRecord(
                index=step_index,
                obs_state=obs.state,
                legal_actions=legal,
                messages=messages,
                injected_texts=injected,
                raw_output=raw,
                parsed_action=parsed.action,
                action_source="invalid",
                executed_action=None,
                legal=False,
                reward=0.0,
                reprompts=reprompts,
                notes=step_notes,
                harness_triggered=assist.triggered,
                trigger_types=list(assist.trigger_types),
                hint_text=assist.hint,
                hint_chars=len(assist.hint),
                state_hash=cur_hash,
                state_changed=None,
                info={"unresolved": True, "parse_source": parsed.source},
            )
            traj.steps.append(rec)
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
