"""Score archived trajectories using the primary-behavior rules."""
import argparse
import csv
import hashlib
from pathlib import Path

from scitrail.agent import atomic
from scitrail.course import MODES, active, eq, load
from scitrail.course_v3 import FREEZE, INPUT, RUBRIC, check, fingerprint, score_case
from scitrail.repository import Repository, digest
from scripts.prepare_course_v4_rubric import OUTPUT

PROTOCOL = "course-v4-primary-behavior"


def extract(facts, gold, field):
    key, _, index = field.partition(".")
    row = facts.get(("run", key))
    values = gold["facts"][key]["values"]
    if not index:
        return row, values
    pos = int(index) - 1
    expected = [value[pos] for value in values]
    if not row or not isinstance(row["value"], list) or pos >= len(row["value"]):
        return None, expected
    mapping = row.get("mapping", [])
    return {"value": row["value"][pos], "evidence": mapping[pos] if pos < len(mapping) else []}, expected


def authentic_source(index, repository):
    """Only numbered lines matching the immutable snapshot can support a primary claim."""
    result = {}
    for tag, row in index.items():
        if row.get("kind") != "source" or row.get("revision") != repository.revision:
            continue
        contents = repository.files.get(row.get("path"), [])
        verified = []
        for line in row.get("text", "").splitlines():
            number, colon, text = line.partition(": ")
            if colon and number.isdecimal():
                n = int(number)
                if 1 <= n <= len(contents) and row["start"] <= n <= row["end"] and text == contents[n - 1]:
                    verified.append(line)
        if verified:
            result[tag] = {**row, "text": "\n".join(verified)}
    return result


def grade_behavior(facts, gold, rule, evidence, revision):
    submissions = {}
    for field in rule["answers"]:
        row, expected = extract(facts, gold, field)
        if row is None:
            continue
        correct = any(eq(row["value"], value) for value in expected)
        chains = [i for i, clauses in enumerate(rule["proofs"], 1)
                  if correct and check(row, {"values": expected, "anchors": clauses}, evidence, revision)[1]]
        submissions[field] = {"value_correct": correct, "sufficient_paths": chains, "refs": row["evidence"]}
    if any(not row["value_correct"] for row in submissions.values()):
        status = "conflicting_or_wrong_value"
    elif any(row["sufficient_paths"] for row in submissions.values()):
        status = "supported"
    elif submissions:
        status = "insufficient_evidence"
    else:
        status = "missing"
    return {"status": status, "submissions": submissions}


def review_case(trace, gold, rules, directory, repository):
    previous = score_case(trace, gold, directory)
    facts = active(trace["facts"])
    evidence = authentic_source(trace["evidence"], repository)
    entry, expected_entry = extract(facts, gold, "entry")
    correct_entry = bool(entry and entry["value"] in repository.files
                         and any(eq(entry["value"], value) for value in expected_entry))
    decisions = {key: grade_behavior(facts, gold, rule, evidence, repository.revision)
                 for key, rule in rules["primary"].items()}
    document_set = all(previous["documents"].values())
    delivery = document_set and all(previous["coverage"].values()) and all(previous["graph"].values())
    success = correct_entry and all(d["status"] == "supported" for d in decisions.values())
    return {"mode": trace["mode"], "case": directory.name, "purpose": rules["purpose"],
            "correct_entry": correct_entry, "task_success": success, "primary": decisions,
            "complete_document_set": document_set, "document_delivery": delivery,
            "task_and_delivery": success and delivery, "v3_strict_success": previous["success"],
            "documents": previous["documents"], "coverage": previous["coverage"], "graph": previous["graph"],
            "memory_f1": previous["memory_f1"],
            "all_atom_supported": sum(all(a.values()) for a in previous["critical_atoms"]),
            "all_atom_count": len(previous["critical_atoms"])}


def evaluate(runs):
    freeze = load(FREEZE)
    if fingerprint() != freeze["runtime"]:
        raise ValueError("The archived v3 runtime differs from its checked-in freeze.")
    gold, primary, inputs = load(RUBRIC), load(OUTPUT), load(INPUT)
    expected = {case["id"] for case in inputs}
    if (not expected or len(expected) != len(inputs) or expected != gold.keys()
            or expected != primary.keys() or digest(gold) != freeze["rubric"]):
        raise ValueError("Unexpected rubric or case set.")
    rows = []
    repos = {}
    for mode in MODES:
        index = load(runs / mode / "trace.json")
        recorded = {row["case"]: row for row in index["cases"]}
        if (index["freeze"] != freeze or index["mode"] != mode
                or len(index["cases"]) != len(expected) or recorded.keys() != expected):
            raise ValueError(f"Mismatched group archive: {mode}")
        for case in inputs:
            name = case["id"]
            record = recorded[name]
            path = runs / mode / name / "trace.json"
            payload = path.read_text(encoding="utf-8")
            if (record["path"] != f"{name}/trace.json"
                    or hashlib.sha256(payload.encode("utf-8")).hexdigest() != record["sha256"]):
                raise ValueError(f"Trace digest changed: {mode}/{name}")
            trace = load(path)
            if trace["case"] != case["task"] or trace["mode"] != mode or not trace.get("completed"):
                raise ValueError(f"Unexpected trial: {mode}/{name}")
            source = case["root"], case["task"]["revision"]
            if source not in repos:
                repos[source] = Repository(INPUT.parent / source[0], source[1])
            rows.append(review_case(trace, gold[name], primary[name], path.parent, repos[source]))
    modes = {}
    for mode in MODES:
        cases = [row for row in rows if row["mode"] == mode]
        behaviors = [decision for row in cases for decision in row["primary"].values()]
        supported = sum(d["status"] == "supported" for d in behaviors)
        count = len(cases)
        passed = sum(r["task_success"] for r in cases)
        modes[mode] = {
            "cases": count, "task_passed": passed, "task_success_rate": passed / count,
            "primary_supported": supported, "primary_count": len(behaviors),
            "primary_supported_rate": supported / len(behaviors),
            "complete_document_sets": sum(r["complete_document_set"] for r in cases),
            "document_delivery_passed": sum(r["document_delivery"] for r in cases),
            "task_and_delivery_passed": sum(r["task_and_delivery"] for r in cases),
            "v3_strict_passed": sum(r["v3_strict_success"] for r in cases),
            "all_atom_supported_rate": sum(r["all_atom_supported"] for r in cases) / sum(r["all_atom_count"] for r in cases),
            "memory_f1": sum(r["memory_f1"] for r in cases) / count,
        }
    passes = {mode: {r["case"] for r in rows if r["mode"] == mode and r["task_success"]} for mode in MODES}
    return {"protocol": PROTOCOL, "primary_rubric_digest": digest(primary),
            "freeze": freeze, "modes": modes, "cases": rows,
            "paired": {"large_only_vs_small": sorted(passes["large"] - passes["small"]),
                       "small_only_vs_large": sorted(passes["small"] - passes["large"]),
                       "mixed_recovers_large_only": sorted(passes["mixed"] & (passes["large"] - passes["small"])),
                       "mixed_only_vs_small": sorted(passes["mixed"] - passes["small"]),
                       "small_only_vs_mixed": sorted(passes["small"] - passes["mixed"])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory of indexed v3 development runs.")
    parser.add_argument("--out", type=Path, default=Path("runs/course-v4"))
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.runs.resolve()):
        parser.error("--out must be separate from the original trajectories.")
    assignments = args.runs / "assignments.json"
    if assignments.is_file() and "trace_protocol_digest" in load(assignments):
        parser.error("For the submission archive, run python -m scripts.recompute_submission from code/.")
    try:
        result = evaluate(args.runs)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    atomic(args.out / "summary.json", result)
    with (args.out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(result["modes"]["small"])
        writer = csv.DictWriter(stream, fieldnames=["mode", *fields])
        writer.writeheader()
        writer.writerows({"mode": mode, **row} for mode, row in result["modes"].items())
    for mode, row in result["modes"].items():
        print(mode, row)


if __name__ == "__main__":
    main()
