"""Step-level agent loop — the minimal closed loop.

Per turn: the harness builds the prompt -> the model emits text -> the harness parses
the model's own action -> the env steps. The executed action is ALWAYS the model's
output. Key invariant (non-substitution):

  If the model fails to produce a legal action within a small re-prompt budget, the
  episode TERMINATES. The loop never substitutes a legal/default/random action, because
  doing so would make the harness a hidden controller and contaminate the trajectory.

Re-prompts add only format/feedback guidance using the *static* action vocabulary
(`game.action_space`) — never the currently-legal subset and never a recommendation —
so the raw and H0+ conditions stay comparable.
"""

from __future__ import annotations

from .games.api import Game, Observation
from .harness.base import Harness
from .leak_audit import audit_trajectory
from .trace_schema import StepRecord, Trajectory


def _repair_note(parsed_action: str | None, action_space: list[str]) -> str:
    vocab = ", ".join(action_space)
    if parsed_action is None:
        return (
            "Your reply did not contain a recognizable action. Reply with exactly one "
            f"action word from: {vocab}. End with a line: Action: <action>."
        )
    return (
        f"The action '{parsed_action}' cannot be applied right now. Choose a different "
        f"action from: {vocab}. End with a line: Action: <action>."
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
    failure_reason: str | None = None
    step_index = 0

    while not obs.terminal and step_index < max_steps:
        messages = harness.build_messages(game, obs, history)
        legal = game.legal_actions(obs)
        reprompts = 0
        parsed = None
        raw = ""

        # Re-prompt only to fix format / illegal-action, never to suggest a move.
        while True:
            raw = model.generate(messages)
            parsed = harness.parse_action(raw, obs, game.action_space)
            if parsed.action is not None and parsed.action in legal:
                break
            if reprompts >= max_reprompts:
                break
            reprompts += 1
            messages = messages + [
                {"role": "user", "content": _repair_note(parsed.action, game.action_space)}
            ]

        legal_ok = parsed.action is not None and parsed.action in legal
        if legal_ok:
            result = game.step(parsed.action)
            rec = StepRecord(
                index=step_index,
                obs_state=obs.state,
                legal_actions=legal,
                messages=messages,
                raw_output=raw,
                parsed_action=parsed.action,
                action_source=parsed.source,
                executed_action=parsed.action,
                legal=True,
                reward=result.reward,
                reprompts=reprompts,
                info=result.info,
            )
            traj.steps.append(rec)
            history.append({"step": step_index, "action": parsed.action, "reward": result.reward})
            traj.total_reward += result.reward
            step_index += 1
            obs = result.obs
        else:
            # No model-authored legal action available -> record and stop. No substitution.
            rec = StepRecord(
                index=step_index,
                obs_state=obs.state,
                legal_actions=legal,
                messages=messages,
                raw_output=raw,
                parsed_action=parsed.action,
                action_source="invalid",
                executed_action=None,
                legal=False,
                reward=0.0,
                reprompts=reprompts,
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
