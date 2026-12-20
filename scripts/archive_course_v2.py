"""Verify and index frozen course traces, and add per-version accounting."""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scitrail.agent import PROTOCOL, Facts, atomic
from scitrail.artifacts import FILES, validate_artifact
from scitrail.course import GOLD, MODES, SNAPSHOT, check, eq, evaluate, evidence_ok, freeze_receipt, load
from scitrail.model import CLOUD_MODEL, CLOUD_TARIFF, LOCAL
from scitrail.repository import Repository, digest


def review_stats(trace, rubric):
    rows = []
    versions = {row["ref"]: row for row in trace["facts"]}
    for review in trace["reviewed"]:
        candidate = review["fact"]
        response = review["answer"]
        key = candidate["key"]
        spec = rubric["facts"].get(key)
        call = trace["calls"][review["call"]]
        previous = versions.get(review["previous"])
        assessed = previous if previous is not None else candidate
        outcome = "unscored"
        before = after = None
        if spec and not spec.get("unresolved"):
            before = any(eq(assessed["value"], gold) for gold in spec["values"])
            after = (any(eq(response["value"], gold) for gold in spec["values"])
                     if review["accepted"] else None)
            outcome = ("unresolved" if after is None else
                       "corrected" if not before and after else
                       "regressed" if before and not after else
                       "maintained_correct" if before else "maintained_wrong")
        rows.append({"key": key, "reason": review["reason"], "candidate": candidate["value"],
                     "previous_ref": review["previous"], "compared_value": assessed["value"],
                     "review_value": response.get("value") if isinstance(response, dict) else None,
                     "accepted_ref": review["accepted"], "compared_correct": before, "review_correct": after,
                     "model": call["model"], "usage": call["usage"], "outcome": outcome})
    return rows


def revision_stats(trace, rubric):
    """Count observable corrections; a rejected review is not an applied revision."""
    index = {row["ref"]: row for row in trace["facts"]}
    decisions = []
    for event in trace["events"]:
        if event["type"] != "revision":
            continue
        old, new = (index[event[k]] for k in ("old", "new"))
        spec = rubric["facts"].get(new["key"])
        if not spec or spec.get("unresolved") or new["scope"] != "run":
            continue
        before_correct, _ = check(old, spec, trace["evidence"])
        after_correct, sufficient = check(new, spec, trace["evidence"])
        decisions.append({"key": new["key"], "old": old["ref"], "new": new["ref"],
                          "before_correct": before_correct, "after_correct": after_correct,
                          "sufficient_final_evidence": sufficient,
                          "revision_correct": not before_correct and after_correct and sufficient})
    return decisions


def replay_detail(trace, invalidate):
    events, rows = [], []
    memory = Facts(rows, events, invalidate=invalidate)
    dangling_reads = []
    seen_artifacts = {}
    for event in trace["events"]:
        if event["type"] == "accept":
            missing = set(event["fact"]["depends"]) - set(memory.active())
            dangling_reads.extend(sorted(missing))
            memory.accept(event["fact"])
        if event["type"] == "artifact":
            seen_artifacts[event["kind"]] = event["refs"]
    effective = memory.active()
    return {"stale_dependency_reads": dangling_reads,
            "stale_final_artifacts": sorted(kind for kind, refs in seen_artifacts.items()
                                            if any(ref not in effective for ref in refs)),
            "active_with_stale_dependency": sorted(ref for ref, row in effective.items()
                                                   if any(dep not in effective for dep in row["depends"])),
            "active": sorted(effective)}


def valid_artifacts(trace, target):
    active = {row["ref"]: row for row in trace["facts"] if row["state"] == "verified"}
    statuses = {}
    for kind, filename in FILES.items():
        path = target / filename
        if kind not in trace["artifacts"] or not path.is_file():
            statuses[kind] = "missing"
            continue
        try:
            validate_artifact(kind, trace["artifacts"][kind], active, trace["case"], trace["evidence"])
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            statuses[kind] = str(error)
        else:
            statuses[kind] = "valid"
    return statuses


def evidence_diagnosis(trace, rubric, grade):
    """Locate failed evidence checks using the evaluator's unchanged source anchors."""
    evidence = trace["evidence"]
    shown = list(dict.fromkeys(tag for call in trace["calls"] for tag in call["visible"]))
    missing = {}
    for key in grade["critical"]:
        result = grade["fields"].get(key)
        if result is None or result["evidence"]:
            continue
        spec = rubric["facts"][key]
        requirements = [spec, *spec.get("items", [])]
        if all(evidence_ok(shown, requirement, evidence) for requirement in requirements):
            status = "shown_but_not_cited"
        elif all(evidence_ok(evidence, requirement, evidence) for requirement in requirements):
            status = "registered_but_not_shown"
        else:
            status = "required_source_not_registered"
        missing[key] = {"status": status, "value_correct": result["value"]}
    return missing


def build(out, delivery, *, partial=False):
    delivery.mkdir(parents=True, exist_ok=True)
    summary = evaluate(out)
    tasks = load(SNAPSHOT)
    rubrics = load(GOLD)
    scored = {(row["mode"], row["case"]): row for row in summary["cases"]}
    receipt = freeze_receipt()
    if receipt != (ROOT / "bench/course-v2.freeze").read_text().strip():
        raise ValueError("Source, task or evaluator has changed since freeze.")
    input_rate, output_rate = CLOUD_TARIFF
    prices = {"models": {CLOUD_MODEL: {"input": input_rate, "output": output_rate}}}
    repositories = {}
    diagnostics = {}
    for mode in MODES:
        group = out / mode
        refs = []
        rows = []
        tokens = defaultdict(Counter)
        for case in tasks:
            case_id = case["id"]
            target = group / case_id
            path = target / "trace.json"
            if not path.is_file():
                if partial:
                    continue
                raise ValueError(f"Missing {mode}/{case_id}")
            trace = load(path)
            if not trace.get("completed"):
                if partial:
                    continue
                raise ValueError(f"Incomplete {mode}/{case_id}")
            task = case["task"]
            snapshot = (case["root"], task["revision"])
            if snapshot not in repositories:
                repositories[snapshot] = Repository(ROOT / "bench" / case["root"], task["revision"])
            identity = digest([PROTOCOL, repositories[snapshot].fingerprint, task, mode, receipt])
            if (trace["identity"] != identity or trace["mode"] != mode or trace["case"] != task
                    or [row["step"] for row in trace["steps"]] != list(range(1, 16))):
                raise ValueError(f"Unexpected trajectory for {mode}/{case_id}")
            refs.append({"case": case_id, "path": path.relative_to(group).as_posix(),
                         "sha256": hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()})
            for call in trace["calls"]:
                usage = call["usage"]
                expected_cloud = mode == "large" or mode == "mixed" and call["role"] == "verifier"
                if (call["model"] != LOCAL) != expected_cloud:
                    raise ValueError(f"Unexpected provider for {mode}/{case_id}/{call['role']}")
                counter = tokens[call["model"]]
                counter.update({"input": usage.get("prompt_tokens", 0),
                                "output": usage.get("completion_tokens", 0),
                                "calls": 1, "seconds": call["seconds"],
                                "requests_without_complete_usage": int(
                                    "prompt_tokens" not in usage or "completion_tokens" not in usage),
                                "transport_retries_before_response": len(call.get("attempts", []))})
            grade, rubric = scored[mode, case_id], rubrics[case_id]
            case_row = {"case": case_id, "artifacts": valid_artifacts(trace, target), "reviews": review_stats(trace, rubric),
                        "unresolved_checkpoints": [r["step"] for r in trace["steps"] if r["state"] == "unresolved"],
                        "switches": [e for e in trace["events"] if e["type"] == "model_switch"],
                        "critical_evidence_failures": evidence_diagnosis(trace, rubric, grade)}
            case_row["revisions"] = revision_stats(trace, rubric)
            final_refs = {r["ref"] for r in trace["facts"] if r["state"] == "verified"}
            case_row["passed_with_retained_critical_correction"] = bool(
                grade["success"] and any(
                    review["model"] != LOCAL and review["outcome"] == "corrected"
                    and review["accepted_ref"] in final_refs and review["key"] in rubric["critical"]
                    for review in case_row["reviews"]))
            if mode == "mixed":
                case_row["replay"] = {"invalidate": replay_detail(trace, True),
                                      "keep_dependents": replay_detail(trace, False)}
            rows.append(case_row)
        if not partial:
            atomic(group / "trace.json", {"schema": "scitrail-course-v2-index", "mode": mode,
                                         "digest_format": "sha256-utf8-lf",
                                         "freeze": receipt, "cases": refs})
        costs = {}
        for model, counts in tokens.items():
            rate = prices["models"].get(model, {"input": 0, "output": 0})
            if model != LOCAL and model not in prices["models"]:
                raise ValueError(f"No published rate recorded for {model}")
            costs[model] = (counts["input"] * rate["input"] + counts["output"] * rate["output"]) / 1_000_000
        revisions = [revision for row in rows for revision in row["revisions"]]
        grades = [scored[mode, row["case"]] for row in rows]
        critical = [[grade["fields"][key] for key in grade["critical"] if key in grade["fields"]]
                    for grade in grades]
        diagnostics[mode] = {"cases": rows,
                             "all_critical_values_correct": sum(all(f["value"] for f in fields) for fields in critical),
                             "all_critical_evidence_sufficient": sum(all(f["evidence"] for f in fields) for fields in critical),
                             "scored_revisions": len(revisions),
                             "critical_evidence_failures": dict(Counter(
                                 item["status"] for row in rows for item in row["critical_evidence_failures"].values()
                             )),
                             "corrected_revisions_with_evidence": sum(r["revision_correct"] for r in revisions),
                             "passed_with_retained_critical_correction": sum(
                                 r["passed_with_retained_critical_correction"] for r in rows), "by_model": dict(tokens), "priced_cny": costs,
                             "reviews": dict(Counter(r["outcome"] for c in rows for r in c["reviews"])),
                             "complete_document_sets": sum(all(v == "valid" for v in c["artifacts"].values()) for c in rows)}
    atomic(delivery / "results.json", summary)
    atomic(delivery / "diagnostics.json", {"freeze": receipt, "pricing": prices, "groups": diagnostics})
    (delivery / "metrics.csv").write_bytes((out / "metrics.csv").read_bytes())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/course-v2")
    parser.add_argument("--delivery", type=Path, default=ROOT / "submission/course-v2")
    parser.add_argument("--partial", action="store_true", help="Use only for intermediate diagnostics.")
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.delivery, partial=args.partial)["modes"], indent=2))


if __name__ == "__main__":
    main()
