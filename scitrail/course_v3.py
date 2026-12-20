"""Run and score the unified branch-aware evaluation."""
import argparse
from collections import Counter
from pathlib import Path

from .agent import atomic
from .artifacts import FILES, validate_artifact
from .course import BENCH, CHECKS, MODES, ROOT, active, eq, execute, load, replay, score
from .repository import Repository, digest
from .agent import PROTOCOL
from .model import CLOUD_MODEL, CLOUD_TARIFF, LOCAL

INPUT = BENCH / "course-v3.json"
RUBRIC = BENCH / "course-v3-gold.json"
FREEZE = BENCH / "course-v3.freeze.json"
# Beijing public list rate per million tokens, with a reproducible uncached-input equivalent.
TARIFF = {CLOUD_MODEL: CLOUD_TARIFF}


def fingerprint():
    paths = {INPUT, *(ROOT / "scitrail").glob("*.py")}
    for item in load(INPUT):
        paths.update(p for p in (BENCH / item["root"]).rglob("*") if p.is_file())
    return digest({p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                   for p in paths})


def edge_passes(artifact, requirement, facts):
    nodes = {node["id"]: node for node in artifact.get("nodes", [])}

    def role(node):
        fact = facts.get(node.get("ref"))
        if fact and fact["scope"] == "run" and fact["key"] == node.get("role"):
            return fact["key"]
        return None

    for edge in artifact.get("edges", []):
        if (role(nodes.get(edge["from"], {})) in requirement["from_roles"]
                and role(nodes.get(edge["to"], {})) in requirement["to_roles"]
                and edge["relation"] in requirement["relations"]
                and any(ref in facts and facts[ref]["scope"] == "run" and facts[ref]["key"] in requirement["via"]
                        for ref in edge["refs"])):
            return True
    return False


def check(row, rule, evidence, revision):
    if not row:
        return False, False
    citations = [evidence[tag] for tag in row["evidence"] if tag in evidence
                 and evidence[tag].get("kind") == "source" and evidence[tag].get("revision") == revision]

    def matches(source, anchor):
        path, first, last, token = anchor
        if source["path"] != path:
            return False
        for line in source["text"].splitlines():
            number, sep, text = line.partition(":")
            if sep and number.isdecimal() and first <= int(number) <= last and token in text:
                return True
        return False

    return (any(eq(row["value"], value) for value in rule["values"]),
            bool(citations) and all(any(matches(source, anchor) for source in citations for anchor in alternatives)
                                    for alternatives in rule.get("anchors", [])))


def memory_score(trace, rubric):
    scores = {}
    for step in CHECKS:
        state = next((s["active"] for s in trace["steps"] if s["step"] == step), [])
        current = active(state)
        ready = {key: spec for key, spec in rubric["facts"].items() if spec["ready"] <= step
                 and not spec.get("unresolved")}
        matched, actual, expected = 0, 0, 0
        for key, spec in ready.items():
            row = current.get(("run", key))
            if key == "method":
                values = spec["values"][0]
                output = row["value"] if row else []
                matched += sum(eq(a, b) for a, b in zip(output, values))
                actual += len(output)
                expected += len(values)
            else:
                expected += 1
                actual += bool(row)
                matched += bool(row and any(eq(row["value"], value) for value in spec["values"]))
        scores[step] = 2 * matched / (actual + expected) if actual + expected else 1.0
    return scores


def score_case(trace, rubric, directory):
    result = score(trace, rubric, directory)
    facts = active(trace["facts"])
    evidence, revision = trace["evidence"], trace["case"]["revision"]
    for key, spec in rubric["facts"].items():
        if key != "method" and not spec.get("unresolved"):
            value, proof = check(facts.get(("run", key)), spec, evidence, revision)
            result["fields"][key] = {"value": value, "evidence": proof}
    by_ref = {row["ref"]: row for row in facts.values()}
    for kind, filename in FILES.items():
        try:
            artifact = trace["artifacts"][kind]
            validate_artifact(kind, artifact, by_ref, trace["case"], trace["evidence"])
            result["documents"][kind] = (directory / filename).is_file()
        except (KeyError, TypeError, AttributeError, ValueError):
            result["documents"][kind] = False
    architecture = trace["artifacts"].get("architecture", {})
    result["graph"] = {name: edge_passes(architecture, rule, by_ref) for name, rule in rubric["graph"].items()}
    method = facts.get(("run", "method"))
    paper = rubric["facts"]["method"]
    result["method_items"] = []
    for i, requirement in enumerate(paper["items"]):
        candidate = None
        if method and i < len(method["value"]) and i < len(method.get("mapping", [])):
            candidate = {"value": method["value"][i], "evidence": method["mapping"][i]}
        accepted = [values[i] for values in paper["values"]]
        good, proof = check(candidate, {**requirement, "values": accepted}, evidence, revision)
        result["method_items"].append({"value": good, "evidence": proof})
    result["fields"]["method"] = {part: all(item[part] for item in result["method_items"])
                                  for part in ("value", "evidence")}
    atoms = [result["fields"][key] for key in rubric["critical"] if key not in {"method", *result["unresolved"]}]
    if "method" in rubric["critical"]:
        atoms.extend(result["method_items"])
    result["critical_atoms"] = atoms
    result["snapshots"] = memory_score(trace, rubric)
    result["memory_f1"] = sum(result["snapshots"].values()) / len(CHECKS)
    result["success"] = (all(all(atom.values()) for atom in atoms) and all(result["unresolved"].values())
                         and all(result["documents"].values()) and all(result["coverage"].values())
                         and all(result["graph"].values()))
    return result


def score_all(out, receipt):
    rubrics = load(RUBRIC)
    if digest(rubrics) != receipt["rubric"]:
        raise ValueError("The scoring rubric changed after freeze.")
    rows = []
    ablation = []
    snapshots = {}
    tasks = load(INPUT)
    planned = len(tasks)
    for mode in MODES:
        for case in tasks:
            path = out / mode / case["id"] / "trace.json"
            if not path.is_file() or not (trace := load(path)).get("completed"):
                continue
            source = case["root"]
            if source not in snapshots:
                snapshots[source] = Repository(BENCH / source).fingerprint
            expected = digest([PROTOCOL, snapshots[source], case["task"], mode, receipt["runtime"]])
            if (trace["mode"] != mode or trace["case"] != case["task"]
                    or trace.get("protocol_fingerprint") != receipt["runtime"] or trace["identity"] != expected):
                raise ValueError(f"Trace input or freeze mismatch: {path}")
            rows.append(score_case(trace, rubrics[case["id"]], path.parent))
            usage_by_model = {}
            for call in trace["calls"]:
                usage = call.get("usage", {})
                counts = usage_by_model.setdefault(call["model"], Counter())
                counts.update({"calls": 1, "input": usage.get("prompt_tokens", 0),
                               "output": usage.get("completion_tokens", 0),
                               "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                               "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                               "missing_usage": int(not all(k in usage for k in ("prompt_tokens", "completion_tokens")))})
            rows[-1]["models"] = usage_by_model
            if mode == "mixed":
                ablation.append({"case": case["id"], "on": replay(trace, True), "off": replay(trace, False)})
    modes = {}
    for mode in MODES:
        cases = [case for case in rows if case["mode"] == mode]
        atoms = [atom for case in cases for atom in case["critical_atoms"]]
        tokens = Counter()
        by_model = {}
        for case in cases:
            tokens.update(case["tokens"])
            for model, counts in case["models"].items():
                by_model.setdefault(model, Counter()).update(counts)
        equivalent = sum((by_model[model]["input"] * TARIFF[model][0] + by_model[model]["output"] * TARIFF[model][1])
                         for model in by_model if model != LOCAL) / 1_000_000
        calls = sum(case["calls"] for case in cases)
        passed = sum(case["success"] for case in cases)
        modes[mode] = {"finished": len(cases), "passed": passed, "planned": planned,
                       "task_success_rate": passed / planned if planned and len(cases) == planned else None,
                       "value_accuracy": sum(atom["value"] for atom in atoms) / len(atoms) if atoms else None,
                       "supported_accuracy": sum(all(atom.values()) for atom in atoms) / len(atoms) if atoms else None,
                       "memory_f1": sum(case["memory_f1"] for case in cases) / len(cases) if cases else None,
                       "input": tokens["input"], "output": tokens["output"], "calls": calls,
                       "strong_ratio": tokens["cloud_calls"] / calls if calls else None,
                       "cloud_cny_equivalent": equivalent, "by_model": by_model}
    result = {"modes": modes, "cases": rows, "memory_replay": ablation,
              "tariff_cny_per_million": TARIFF,
              "tariff_source": "https://help.aliyun.com/zh/model-studio/model-pricing",
              "tariff_basis": "Beijing public list rates; all input priced as uncached; actual billing unverified"}
    atomic(out / "summary.json", result)
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--case", action="append")
    run.add_argument("--mode", action="append", choices=MODES)
    run.add_argument("--ledger", type=Path, default=Path("private/quota.sqlite3"))
    run.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    scorer = sub.add_parser("score")
    scorer.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "freeze":
        atomic(FREEZE, {"runtime": fingerprint(), "rubric": digest(load(RUBRIC))})
        return
    receipt = load(FREEZE)
    if args.cmd == "run":
        if fingerprint() != receipt["runtime"]:
            raise ValueError("The runtime or public cases changed after freeze.")
        execute(args, snapshot=INPUT, receipt=receipt["runtime"])
    else:
        print(score_all(args.out, receipt))


if __name__ == "__main__":
    main()
