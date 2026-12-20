"""Shared source-anchored grading for the historical and personal experiments."""
from .course import active, eq
from .course_v3 import check, score_case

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
