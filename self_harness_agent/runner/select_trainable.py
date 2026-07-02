"""CLI: select *trainable* trajectories from a run directory — the three-sieve filter.

`eligible_for_rl` only proves "no leak + model-authored". It does NOT prove a trajectory
is worth training on. A trajectory is trainable only if it is (1) a clean success, (2)
internalizable — small distribution gap between the composite policy pi_h=(model+harness)
and the bare policy pi_0, so stripping the harness leaves a coherent decision sequence —
and (3) behaviorally healthy. We apply three sieves, keeping facts only (no action re-rank):

  Sieve 1 — QUALITY: a clean success that did NOT wander. `solved` (or net reward > 0 for
    games with no solved flag) AND revisit-rate <= --max-revisit. revisit-rate
    = 1 - unique_state_hashes / steps; a high value means the model kept returning to the
    same board (it stumbled onto the answer by circling), which would teach circling.

  Sieve 2 — INTERNALIZABLE (distribution gap). The harness footprint on the trajectory
    must be small, and crucially the footprint differs BY HARNESS TYPE:
      * contingent / no-scaffold harnesses (h0, h1, h3): footprint = per-step injected
        nudges -> gate on intervention_rate <= --max-intervention AND hint_char_ratio.
      * constant-rail harnesses (h2): the footprint is NOT a per-step hint — it is the
        ALWAYS-ON scaffold baked into the system prompt (the forced <notes> template every
        turn). intervention_rate is structurally 0 for h2, so the per-step gate misses it
        entirely. We detect the constant rail via `scaffold_pollution` (the harness forces
        a notes/scratchpad protocol on every turn) and, by default, DROP those episodes
        from the SFT set (they are not cleanly strippable). Override with --keep-scaffold
        to keep them (e.g. for an ablation), but they should not seed the internalization
        SFT — see docs/insights_and_plan.md §2.2 / §6.

  Sieve 3 — HEALTH: no-op rate <= --max-noop. Many `state_changed == False` executed steps
    mean the model emitted ineffective actions; even a final success is a dirty path.

Outputs: `<out_dir>/sft_selected.jsonl` (episodes passing all three sieves, with their
condition + per-episode sieve facts) and `<out_dir>/selection.json` (per-file counts and
the thresholds used). The RL set (every `eligible_for_rl` episode) is reported too — RL can
consume negative returns, so only the leak/authored gate applies there; the three sieves are
the SFT-warmstart gate.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

from ..trace_schema import load_jsonl

# Harnesses that bake an always-on scaffold (forced notes protocol) into every turn. Their
# pollution lives in the system prompt, not in per-step hints, so the intervention gate can't
# see it; they are dropped from the SFT set unless --keep-scaffold is passed.
_CONSTANT_RAIL_HARNESSES = set()  # memory-h2 removed; h2 is now a cheat, gated by leak


def _solved(traj: dict) -> bool:
    steps = traj.get("steps", [])
    return bool(steps and steps[-1].get("info", {}).get("solved", False))


def _success(traj: dict) -> bool:
    """Positive outcome: solved, or (for games with no solved flag) net reward > 0."""
    return _solved(traj) or float(traj.get("total_reward", 0.0)) > 0.0


def _revisit_rate(traj: dict) -> float:
    hashes = [s.get("state_hash") for s in traj.get("steps", []) if s.get("state_hash")]
    if not hashes:
        return 0.0
    return 1.0 - len(set(hashes)) / len(hashes)


def _noop_rate(traj: dict) -> float:
    executed = [s for s in traj.get("steps", []) if s.get("executed_action") is not None]
    if not executed:
        return 0.0
    noop = sum(1 for s in executed if s.get("state_changed") is False)
    return noop / len(executed)


def _intervention_rate(traj: dict) -> float:
    steps = traj.get("steps", [])
    if not steps:
        return 0.0
    return sum(1 for s in steps if s.get("harness_triggered")) / len(steps)


def _hint_char_ratio(traj: dict) -> float:
    hint = sum(int(s.get("hint_chars", 0) or 0) for s in traj.get("steps", []))
    raw = sum(len(s.get("raw_output", "") or "") for s in traj.get("steps", []))
    return hint / raw if raw else 0.0


def _is_constant_rail(traj: dict) -> bool:
    return traj.get("harness_id") in _CONSTANT_RAIL_HARNESSES


def _sieve_facts(traj: dict) -> dict:
    return {
        "harness_id": traj.get("harness_id"),
        "solved": _solved(traj),
        "success": _success(traj),
        "revisit_rate": round(_revisit_rate(traj), 3),
        "noop_rate": round(_noop_rate(traj), 3),
        "intervention_rate": round(_intervention_rate(traj), 3),
        "hint_char_ratio": round(_hint_char_ratio(traj), 4),
        "constant_rail": _is_constant_rail(traj),
    }


def _passes(traj: dict, args) -> tuple[bool, str]:
    """Return (kept, reason-if-dropped). All three sieves must pass."""
    if not traj.get("eligible_for_rl"):
        return False, "not_rl_eligible"
    if not _success(traj):
        return False, "not_success"
    if _revisit_rate(traj) > args.max_revisit:
        return False, "high_revisit"
    if _noop_rate(traj) > args.max_noop:
        return False, "high_noop"
    if _intervention_rate(traj) > args.max_intervention:
        return False, "high_intervention"
    if _hint_char_ratio(traj) > args.max_hint_ratio:
        return False, "high_hint_ratio"
    if _is_constant_rail(traj) and not args.keep_scaffold:
        return False, "constant_rail_scaffold"
    return True, ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", required=True, help="run dir with <game>_<cond>.jsonl files")
    p.add_argument("--out-dir", default="", help="defaults to --in-dir")
    p.add_argument("--max-revisit", type=float, default=0.30, help="sieve 1: max revisit-rate")
    p.add_argument("--max-intervention", type=float, default=0.50, help="sieve 2: max per-step intervention rate")
    p.add_argument("--max-hint-ratio", type=float, default=0.05, help="sieve 2: max hint_chars / raw_chars")
    p.add_argument("--max-noop", type=float, default=0.30, help="sieve 3: max no-op (state-unchanged) rate")
    p.add_argument("--keep-scaffold", action="store_true",
                   help="keep constant-rail (h2) episodes in the SFT set (default: drop — not cleanly strippable)")
    args = p.parse_args()
    out_dir = args.out_dir or args.in_dir

    selection = {
        "in_dir": args.in_dir,
        "thresholds": {"max_revisit": args.max_revisit, "max_intervention": args.max_intervention,
                       "max_hint_ratio": args.max_hint_ratio, "max_noop": args.max_noop,
                       "keep_scaffold": args.keep_scaffold},
        "by_file": {}, "totals": {},
    }
    sft_selected: list[dict] = []
    tot = {"episodes": 0, "rl_eligible": 0, "sft_selected": 0, "leaky": 0, "contaminated": 0}
    drop_reasons: dict[str, int] = {}

    for path in sorted(glob.glob(os.path.join(args.in_dir, "*_*.jsonl"))):
        fname = os.path.basename(path)
        trajs = load_jsonl(path)
        n = len(trajs)
        rl = [t for t in trajs if t.get("eligible_for_rl")]
        kept = []
        for t in trajs:
            ok, reason = _passes(t, args)
            if ok:
                rec = dict(t)
                rec["_source_file"] = fname
                rec["_sieve"] = _sieve_facts(t)
                sft_selected.append(rec)
                kept.append(t)
            elif reason:
                drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
        leaky = sum(1 for t in trajs if t.get("leak_hits"))
        contam = sum(1 for t in trajs if t.get("action_source") != "model")
        selection["by_file"][fname] = {
            "game": trajs[0].get("game") if trajs else None,
            "harness_id": trajs[0].get("harness_id") if trajs else None,
            "episodes": n,
            "rl_eligible": len(rl),
            "success": sum(1 for t in trajs if _success(t)),
            "sft_selected": len(kept),
            "leaky": leaky,
            "contaminated": contam,
        }
        tot["episodes"] += n
        tot["rl_eligible"] += len(rl)
        tot["sft_selected"] += len(kept)
        tot["leaky"] += leaky
        tot["contaminated"] += contam

    selection["totals"] = tot
    selection["drop_reasons"] = drop_reasons

    os.makedirs(out_dir, exist_ok=True)
    sft_path = os.path.join(out_dir, "sft_selected.jsonl")
    with open(sft_path, "w", encoding="utf-8") as f:
        for t in sft_selected:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    sel_path = os.path.join(out_dir, "selection.json")
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump(selection, f, ensure_ascii=False, indent=2)

    print(f"{'file':28s}{'eps':>6s}{'rl':>6s}{'succ':>6s}{'sft':>6s}{'leak':>6s}{'contam':>8s}")
    for fname, r in selection["by_file"].items():
        print(f"{fname:28s}{r['episodes']:6d}{r['rl_eligible']:6d}{r['success']:6d}{r['sft_selected']:6d}"
              f"{r['leaky']:6d}{r['contaminated']:8d}")
    print(f"{'TOTAL':28s}{tot['episodes']:6d}{tot['rl_eligible']:6d}{'':6s}{tot['sft_selected']:6d}"
          f"{tot['leaky']:6d}{tot['contaminated']:8d}")
    print(f"\ndrop reasons: {drop_reasons}")
    print(f"wrote {sft_path}\nwrote {sel_path}")


if __name__ == "__main__":
    main()
