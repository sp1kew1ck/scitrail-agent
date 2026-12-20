"""Extract pre-specified comparisons and technical diagnostics from a full run bundle."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from scitrail.agent import atomic
from scitrail.artifacts import FILES, refs_of
from scitrail.course import load
from scitrail.model import parse_object
from scripts.analyze_confirmation import costs, inputs, replay, trial, verify
from scripts.confirm_course import ARMS, OUTPUT, RUBRIC, RUNS
from scripts.score_course_v4 import authentic_source, grade_behavior


def audit_reviews(trace, repo, gold, primary):
    current_writes = {}
    audited = []
    source = authentic_source(trace["evidence"], repo)
    for event in trace["events"]:
        if event["type"] == "accept":
            current_writes[event["result"]] = event["fact"]
            continue
        if event["type"] != "review" or event["review_kind"] != "independent":
            continue
        proposal = event["fact"]
        field = proposal["scope"], proposal["key"]
        previous = event["packet"]["previous"] if event["previous"] else None
        accepted = current_writes.get(event["accepted"])
        impacted = {name: rule for name, rule in primary.items()
                    if any(key.split(".")[0] == field[1] for key in rule["answers"])}
        transitions = {}
        for name, rule in impacted.items():
            transitions[name] = {
                stage: grade_behavior({field: row} if row else {}, gold, rule, source, repo.revision)
                for stage, row in (("before", previous), ("accepted", accepted))
            }
        call = trace["calls"][event["call"]]
        audited.append({"key": field[1], "reason": event["reason"], "accepted": event["accepted"],
                        "model": call["model"], "first_call": event["first_call"], "last_call": event["call"],
                        "visible": call["visible"], "before_value": previous["value"] if previous else None,
                        "accepted_value": accepted["value"] if accepted else None, "primary": transitions})
    return audited


def summarize(out):
    receipt, allocation = verify(out)
    results = load(out / "summary.json")
    gold, rules = load(RUBRIC), load(OUTPUT)
    stats = {arm: {"providers": {}, "stale_publications": [], "documents": Counter()}
             for arm in ARMS}
    timings = {arm: [] for arm in ARMS}
    all_calls = []
    routed = []
    treatment = {}
    observed_revisions = []
    for case, task, repo in inputs():
        for arm in ARMS:
            trace, directory = trial(out, case, task, repo, arm, allocation[case], receipt)
            summary = stats[arm]
            events = trace["events"]
            summary["revisions"] = summary.get("revisions", 0) + sum(e["type"] == "revision" for e in events)
            if arm != "mixed-no-invalidation" and any(event["type"] == "revision" for event in events):
                observed_revisions.append({"arm": arm, "case": case, "on": replay(events, True),
                                           "off": replay(events, False)})
            all_calls.extend(call for call in trace["calls"] if not call.get("reused_prefix"))
            expired = {old for e in events if e["type"] == "revision" for old in e["invalidated"]}
            stale = {row["ref"] for row in trace["facts"] if row["state"] != "verified"} | expired
            # A dependency may remain marked verified when automatic invalidation is disabled.
            while True:
                expanded = stale | {row["ref"] for row in trace["facts"] if stale.intersection(row["depends"])}
                if expanded == stale:
                    break
                stale = expanded
            for kind, filename in FILES.items():
                if not (directory.parent / filename).is_file():
                    continue
                summary["documents"][kind] += 1
                refs = sorted(set(refs_of(trace["artifacts"][kind])) & stale)
                if refs:
                    summary["stale_publications"].append({"case": case, "document": kind, "refs": refs})
            for call in trace["calls"]:
                model = call["model"]
                bucket = summary["providers"].setdefault(model, Counter())
                parsed = parse_object(call["content"])
                bucket.update({"calls": 1, "length_finish": int(call.get("finish_reason") == "length"),
                               "non_object_response": int(not isinstance(parsed, dict)),
                               "reused_prefix": int(bool(call.get("reused_prefix"))),
                               "retries": len(call.get("attempts", []))})
                if call.get("seconds") is not None:
                    timings[arm].append(call["seconds"])
            if arm == "mixed":
                routed.extend({"case": case, **review} for review in
                              audit_reviews(trace, repo, gold[case], rules[case]["primary"]))
                revisions = [event for event in events if event["type"] == "revision"]
                activated = [event for event in revisions if len(event["invalidated"]) > 1]
                repair = [event for event in events if event["type"] == "review" and
                          event["reason"] == "invalidated_dependency"]
                treatment[case] = {"revisions": len(revisions), "activation_events": len(activated),
                                   "newly_invalidated_facts": sorted({ref for event in activated
                                                                      for ref in event["invalidated"] if ref != event["old"]}),
                                   "targeted_reviews": len(repair), "targeted_recoveries": sum(
                                       event["accepted"] is not None for event in repair)}
            if arm == "mixed-no-invalidation":
                treatment[case]["shared_requests"] = sum(bool(call.get("reused_prefix")) for call in trace["calls"])
                treatment[case]["new_control_requests"] = sum(not call.get("reused_prefix") for call in trace["calls"])
    for arm, periods in timings.items():
        stats[arm]["inference_request_seconds_sum"] = sum(periods)
        stats[arm]["inference_request_seconds_mean"] = mean(periods) if periods else None
        stats[arm]["memory_f1_by_stage"] = {step: mean(row[arm]["by_stage"][step] for row in results["cases"].values())
                                           for step in ("4", "9", "13")}
    comparisons = {}
    for pair, outcomes in results["paired"].items():
        first, second = pair.split("_vs_")
        paired_cases = sum(len(cases) for cases in outcomes.values())
        comparisons[pair] = {"first": first, "second": second, **{k: len(v) for k, v in outcomes.items()},
                             "success_delta_pp": (len(outcomes["only_first"]) - len(outcomes["only_second"])) / paired_cases * 100}
    offline = {setting: {
        "revisions": sum(row[setting]["revisions"] for row in results["offline_replay"]),
        "opportunities": sum(row[setting]["revision_opportunities"] for row in results["offline_replay"]),
        "stale_dependency_events": sum(row[setting]["stale_dependency_events"] for row in results["offline_replay"]),
        "stale_publications": sum(len(row[setting]["published_documents_with_stale_dependencies"])
                                  for row in results["offline_replay"]),
    } for setting in ("on", "off")}
    shadow_calls = [call for row in results["shadow"] if row["status"] == "paired"
                    for arm in row["outcomes"]
                    for call in load(out / "shadow" / row["case"] / arm / "trace.json")["calls"]]
    usage, fee = costs(all_calls + shadow_calls)
    activated = [case for case, row in treatment.items() if row["activation_events"]]
    activated_outcomes = {arm: sum(results["cases"][case][arm]["task_success"] for case in activated)
                          for arm in ("mixed", "mixed-no-invalidation")} if activated else None
    result = {"runtime": receipt["digest"], "comparisons": comparisons, "run_diagnostics": stats,
              "mixed_independent_reviews": routed, "offline_totals": offline,
              "online_treatment": treatment, "online_activated_cases": activated,
              "online_activated_core_passes": activated_outcomes,
              "natural_revision_replays": observed_revisions,
              "all_experiment_usage": usage, "all_experiment_equivalent_cny": fee,
              "strong_only_cases_recovered_by_mixed": [
                  case for case in results["paired"]["large_vs_small"]["only_first"]
                  if results["cases"][case]["mixed"]["task_success"]
              ]}
    atomic(out / "analysis-data.json", result)
    print(json.dumps({"comparisons": comparisons, "offline_totals": offline,
                      "strong_only_cases_recovered_by_mixed": result["strong_only_cases_recovered_by_mixed"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS)
    summarize(parser.parse_args().out)
