import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from scitrail.agent import AgentRun, reviewer_response
from scitrail.course import load
from scitrail.model import LOCAL, parse_object
from scitrail.repository import digest
from scripts.analyze_confirmation import inputs, trial, verify
from scripts.confirm_course import ARMS, OUTPUT, RUBRIC
from scripts.score_course_v4 import authentic_source, grade_behavior


def check_shadow(out, case, source, provider, row, primary, gold, task, repo, receipt):
    keys = {field.split(".")[0] for rule in primary.values() for field in rule["answers"]}
    review = next((r for r in source["reviewed"]
                   if r["review_kind"] == "independent" and r["fact"]["key"] in keys), None)
    directory = out / "shadow" / case
    if load(directory / "pair.json") != row:
        raise ValueError(f"Shadow result changed: {case}")
    if review is None:
        if row["status"] != "no_eligible_verification":
            raise ValueError(f"Unexpected shadow trial: {case}")
        return
    packet = review["packet"]
    if (row["status"] != "paired" or row["key"] != review["fact"]["key"]
            or row["trigger"] != review["reason"] or row["visible"] != packet["visible"]):
        raise ValueError(f"Wrong selection or evidence packet: {case}")
    impacted = {key: rule for key, rule in primary.items()
                if any(field.split(".")[0] == row["key"] for field in rule["answers"])}
    expected_evidence = {tag: evidence for tag, evidence in source["evidence"].items()
                         if int(tag[1:]) <= packet["evidence_size"]}
    for arm, model in (("small", LOCAL), ("large", provider)):
        path = directory / arm
        decision = load(path / "decision.json")
        trace = load(path / "trace.json")
        if len(trace["calls"]) != 1:
            raise ValueError(f"Unexpected shadow call count: {case}/{arm}")
        call = trace["calls"][0]
        if (decision != row["outcomes"][arm] or decision["provider"] != model
                or call["model"] != model or call["served_model"] != model
                or call["visible"] != row["visible"] or trace["evidence"] != expected_evidence
                or call["usage"] != decision["usage"]):
            raise ValueError(f"Invalid shadow evidence, decision or model: {case}/{arm}")
        proposal = {**review["fact"], "depends": []}
        old = deepcopy(packet["previous"]) if "ref" in packet["previous"] else None
        prior = {(old["scope"], old["key"]): old} if old else {}
        before = {key: grade_behavior(prior, gold, rule, authentic_source(source["evidence"], repo),
                                      repo.revision)["status"] for key, rule in impacted.items()}
        with TemporaryDirectory() as path:
            run = AgentRun(repo, task, path, arm, None, provider, protocol_fingerprint=receipt["digest"])
            run.state["evidence"] = expected_evidence
            if old:
                run.facts.rows.append(old)
            accepted, answer = run.adjudicate(proposal, old, reviewer_response(parse_object(call["content"])),
                                               packet["visible"], independent=True)
            written = next((fact for fact in run.facts.rows if fact["ref"] == accepted), None)
        facts = {(written["scope"], written["key"]): written} if written else {}
        evidence = authentic_source(expected_evidence, repo)
        outcomes = {key: grade_behavior(facts, gold, rule, evidence, repo.revision)["status"]
                    for key, rule in impacted.items()}
        if (accepted != decision["accepted"] or answer != decision["answer"]
                or trace["facts"] != run.facts.rows or outcomes != decision["behaviors"]
                or before != decision["before"]
                or decision["supported"] != all(status == "supported" for status in outcomes.values())):
            raise ValueError(f"Shadow decision failed offline adjudication: {case}/{arm}")


def check_prefix(reference, control, rows, case):
    treated_at = next((e["call_count"] for e in reference["events"]
                       if e["type"] == "revision" and len(e["invalidated"]) > 1), None)
    common = 0
    for call in control["calls"]:
        if not call.get("reused_prefix"):
            break
        if common >= len(reference["calls"]):
            raise ValueError(f"Extra reused response: {case}")
        expected = reference["calls"][common]
        if {key: value for key, value in call.items() if key != "reused_prefix"} != expected:
            raise ValueError(f"Reused response differs from the reference: {case}/{common}")
        common += 1
    if any(call.get("reused_prefix") for call in control["calls"][common:]):
        raise ValueError(f"Reuse resumed after divergence: {case}")
    if treated_at is None:
        if (common != len(reference["calls"]) or common != len(control["calls"])
                or any(reference[key] != control[key] for key in ("facts", "artifacts", "evidence", "steps"))
                or rows["mixed"]["task_success"] != rows["mixed-no-invalidation"]["task_success"]):
            raise ValueError(f"Untreated control does not match the reference: {case}")
    elif common < treated_at:
        raise ValueError(f"The control diverged before the first eligible revision: {case}")


def main():
    parser = argparse.ArgumentParser(description="Verify a development run with completed shadow and control data.")
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.out is None:
        parser.error("Supply the directory of an online development run, or run "
                     "python -m scripts.verify_confirmation from the submission code/ directory.")
    out = args.out
    try:
        receipt, assignments = verify(out)
        s = load(out / "summary.json")
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    tasks = {case: (task, repo) for case, task, repo in inputs()}
    shadow = {row["case"]: row for row in s["shadow"]}
    expected = set(tasks)
    if (receipt != s["freeze"] or len(expected) != 13 or set(s["cases"]) != expected
            or len(s["shadow"]) != 13 or set(shadow) != expected or len(s["controls"]) != 8):
        raise ValueError("Incomplete experiment bundle.")
    rules, gold = load(OUTPUT), load(RUBRIC)
    for arm in ARMS:
        index = load(out / arm / "trace.json")
        if (index["freeze"] != receipt or index["arm"] != arm or len(index["cases"]) != 13
                or {r["case"] for r in index["cases"]} != expected):
            raise ValueError(f"Wrong index for {arm}")
        for entry in index["cases"]:
            case = entry["case"]
            if entry["path"] != f"{case}/trace.json" or entry["assigned_strong"] != assignments[case]:
                raise ValueError("Unexpected trace path")
            trace, path = trial(out, case, *tasks[case], arm, assignments[case], receipt)
            if digest(trace) != entry["sha256"]:
                raise ValueError(f"Trace changed: {path}")
            if arm == "mixed":
                check_shadow(out, case, trace, assignments[case], shadow[case], rules[case]["primary"],
                             gold[case], *tasks[case], receipt)
            elif arm == "mixed-no-invalidation":
                reference = load(out / "mixed" / case / "trace.json")
                check_prefix(reference, trace, s["cases"][case], case)
    if any(not (out / p).is_file() for p in ("metrics.csv", "cost-success.svg", "cost-memory.svg")):
        raise ValueError("Missing result outputs.")
    print(f"Verified {len(expected) * len(ARMS)} trajectory digests, "
          f"{len(shadow)} shadow records, {len(s['controls'])} controls, and experiment artifacts.")


if __name__ == "__main__":
    main()
