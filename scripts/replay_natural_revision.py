"""Continue both memory policies from an observed revision in a formal trajectory."""
import argparse
from pathlib import Path

from scitrail.agent import AgentRun, atomic
from scitrail.artifacts import FILES, refs_of
from scitrail.course import load
from scitrail.model import Ledger, Models
from scitrail.repository import digest
from scripts.analyze_confirmation import costs, inputs, replay, trial, verify
from scripts.confirm_course import ARMS, MAX_OUTPUT, OUTPUT, ROOT, RUBRIC, RUNS, SharedPrefix
from scripts.score_course_v4 import review_case
from scripts.verify_confirmation import check_prefix


def stats(trace, folder):
    active = {fact["ref"]: fact for fact in trace["facts"] if fact["state"] == "verified"}
    stale = set()
    while True:
        expanded = stale | {ref for ref, fact in active.items()
                            if any(dep not in active or dep in stale for dep in fact["depends"])}
        if stale == expanded:
            break
        stale = expanded
    outputs = [kind for kind, name in FILES.items() if (folder / name).is_file()]
    return {"published": outputs, "stale_active_facts": sorted(stale),
            "stale_publications": {kind: sorted(set(refs_of(trace["artifacts"][kind])) & stale)
                                   for kind in outputs if set(refs_of(trace["artifacts"][kind])) & stale},
            "recoveries": sum(r["reason"] == "invalidated_dependency" and bool(r["accepted"])
                              for r in trace["reviewed"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=[arm for arm, (_, invalidate) in ARMS.items() if invalidate])
    parser.add_argument("case")
    parser.add_argument("--out", type=Path, default=RUNS)
    parser.add_argument("--verify-only", action="store_true", help="Recompute and verify the saved result offline.")
    args = parser.parse_args()
    receipt, providers = verify(args.out)
    task, repo = {case: (task, repo) for case, task, repo in inputs()}[args.case]
    model = providers[args.case]
    reference, path = trial(args.out, args.case, task, repo, args.arm, model, receipt)
    first = next((event for event in reference["events"]
                  if event["type"] == "revision" and len(event["invalidated"]) > 1), None)
    if first is None:
        raise ValueError("The chosen formal trajectory never activated recursive invalidation.")

    dest = args.out / "natural-revision" / args.arm / args.case
    mode = ARMS[args.arm][0]
    if args.verify_only:
        control = load(dest / "trace.json")
    else:
        client = Models(Ledger(ROOT / "private/quota.sqlite3"), max_output=MAX_OUTPUT)
        arm = AgentRun(repo, task, dest, mode, client, model,
                       protocol_fingerprint=receipt["digest"], invalidate=False)
        arm.model = SharedPrefix(client, reference, arm.state["calls"])
        control = arm.run()
    expected = digest([receipt["protocol"], repo.fingerprint, task, mode, receipt["digest"], False, model, True])
    if (not control.get("completed") or control["identity"] != expected or control["case"] != task
            or [step["step"] for step in control["steps"]] != list(range(1, 16))):
        raise ValueError("Incomplete or mismatched continuation.")
    grade, rules = load(RUBRIC)[args.case], load(OUTPUT)[args.case]
    scores = {"mixed": review_case(reference, grade, rules, path.parent, repo),
              "mixed-no-invalidation": review_case(control, grade, rules, dest, repo)}
    check_prefix(reference, control, scores, args.case)
    new_calls = [call for call in control["calls"] if not call.get("reused_prefix")]
    usage, fee = costs(new_calls)
    result = {"case": args.case, "formal_source_arm": args.arm, "freeze": receipt["digest"],
              "activation": first, "reference_calls": len(reference["calls"]),
              "shared_requests": len(control["calls"]) - len(new_calls), "new_requests": len(new_calls),
              "on": stats(reference, path.parent), "off": stats(control, dest),
              "fixed_event_replay": {"on": replay(reference["events"], True),
                                     "off": replay(reference["events"], False)},
              "core_success": {"on": scores["mixed"]["task_success"], "off": scores["mixed-no-invalidation"]["task_success"]},
              "new_usage": usage, "new_equivalent_cny": fee}
    if args.verify_only:
        if load(dest / "comparison.json") != result:
            raise ValueError("The supplemental comparison differs from the saved result.")
    else:
        atomic(dest / "comparison.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
