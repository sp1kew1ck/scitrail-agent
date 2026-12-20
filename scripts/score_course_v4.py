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
from scitrail.grading import authentic_source, extract, grade_behavior, review_case

PROTOCOL = "course-v4-primary-behavior"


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
