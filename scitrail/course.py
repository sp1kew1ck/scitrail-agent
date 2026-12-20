"""Course-only runner and evaluator. The product runner does not import this module."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agent import AgentRun, Facts, atomic
from .artifacts import FILES, refs_of
from .model import CLOUD_MODEL, CLOUD_TARIFF, LOCAL, Ledger, Models
from .repository import Repository, digest

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
MODES = ("small", "large", "mixed")
CHECKS = (3, 6, 9, 12, 15)
SNAPSHOT = BENCH / "course-v2.json"
GOLD = BENCH / "course-v2-gold.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_receipt():
    names = [*sorted((ROOT / "scitrail").glob("*.py")), SNAPSHOT, GOLD]
    for row in load(SNAPSHOT):
        names.extend(sorted(p for p in (BENCH / row["root"]).rglob("*") if p.is_file()))
    return digest({p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8", errors="replace") for p in names})


def execute(args, *, snapshot=SNAPSHOT, receipt=None):
    if receipt is None:
        raise ValueError("Frozen runtime or benchmark changed.")
    config = load(snapshot)
    selected = [row for row in config if not args.case or row["id"] in args.case]
    if not selected:
        raise ValueError("No benchmark case selected.")
    ledger = Ledger(args.ledger)
    model = Models(ledger, max_output=1150)
    modes = args.mode or MODES
    for offset in range(0, len(selected), args.workers):
        batch = selected[offset:offset+args.workers]
        jobs = []
        for row in batch:
            case, repo = row["task"], Repository(BENCH / row["root"], row["task"]["revision"])
            cloud = CLOUD_MODEL
            if set(modes) - {"small"} and not any(
                    (args.out / m / row["id"] / "trace.json").is_file() for m in ("large", "mixed")):
                ledger.choose(30_000 if "large" in modes else 5000)
            jobs.extend((repo, case, row["id"], mode, cloud) for mode in modes)
        with ThreadPoolExecutor(max_workers=min(len(jobs), args.workers * 2)) as pool:
            futures = {pool.submit(AgentRun(repo, case, args.out / mode / case_id, mode, model, cloud,
                                            protocol_fingerprint=receipt).run): (case_id, mode)
                       for repo, case, case_id, mode, cloud in jobs}
            for future, (case_id, mode) in futures.items():
                state = future.result()
                print(f"{mode:5} {case_id:17} {len(state['steps'])} checkpoints, {len(state['calls'])} decisions", flush=True)
    print(json.dumps(ledger.summary(), ensure_ascii=False), flush=True)


ALIASES = {
    "np.memmap": "memmap", "numpy.memmap": "memmap", "f.cross_entropy": "cross_entropy",
    "nn.nllloss": "nllloss", "torch.nn.nllloss": "nllloss", "torch.nn.functional.cross_entropy": "cross_entropy",
}


def norm(value):
    if isinstance(value, str):
        name = value.strip().casefold()
        return ALIASES.get(name, name)
    if isinstance(value, list):
        return [norm(i) for i in value]
    return value


def eq(a, b):
    return type(a) is type(b) and norm(a) == norm(b)


def evidence_ok(refs, criterion, idx):
    evidence = [idx[r] for r in refs if r in idx]
    for alternatives in criterion.get("anchors", []):
        if not any(row.get("path") == path
                   and row["start"] <= high and row["end"] >= low
                   and snippet in row["text"]
                   for path, low, high, snippet in alternatives for row in evidence):
            return False
    return bool(evidence)


def active(rows):
    return {(r["scope"], r["key"]): r for r in rows if r["state"] == "verified"}


def check(row, gold, index):
    if not row:
        return False, False
    correct = any(eq(row["value"], answer) for answer in gold["values"])
    enough = evidence_ok(row["evidence"], gold, index)
    for i, criterion in enumerate(gold.get("items", [])):
        mapping = row.get("mapping", [])
        enough = enough and i < len(mapping) and evidence_ok(mapping[i], criterion, index)
    return correct, bool(enough)


def trace_files(path):
    return sorted(path.glob("*/*/trace.json"))


def score(trace, rubric, directory):
    facts, evidence = active(trace["facts"]), trace["evidence"]
    targets = rubric["facts"]
    fields = {key: dict(zip(("value", "evidence"), check(facts.get(("run", key)), spec, evidence)))
              for key, spec in targets.items() if not spec.get("unresolved")}
    unresolved = {key: any(e["type"] == "unresolved" and e["fact"]["key"] == key
                           and any(term.casefold() in e["fact"].get("reason", "").casefold() for term in spec["unresolved"])
                           for e in trace["events"]) and ("run", key) not in facts
                  for key, spec in targets.items() if spec.get("unresolved")}
    known = {r["ref"] for r in facts.values()}
    artifacts = trace["artifacts"]
    docs = {kind: kind in artifacts and (directory / filename).is_file()
            and all(ref in known for ref in refs_of(artifacts[kind]))
            for kind, filename in FILES.items()}
    linked = {kind: {ref.split(".", 1)[-1].split("@")[0] for ref in refs_of(artifact)}
              for kind, artifact in artifacts.items()}
    coverage = {kind: all(key in linked.get(kind, ()) for key in keys)
                for kind, keys in rubric["document_facts"].items()}
    edges = artifacts.get("architecture", {}).get("edges", [])
    relations = {
        key: any(edge["relation"] in spec["relations"] and any(
            ref in known and ref.split(".", 1)[-1].split("@")[0] in spec["via"] for ref in edge["refs"]
        ) for edge in edges)
        for key, spec in rubric["graph"].items()
    }
    snapshots = {}
    for step in CHECKS:
        ref = {key for key, spec in targets.items() if spec["ready"] <= step and not spec.get("unresolved")}
        state = next((s["active"] for s in trace["steps"] if s["step"] == step), [])
        rows = {key: row for (scope, key), row in active(state).items() if scope == "run" and key in targets}
        matching = sum(any(eq(rows[k]["value"], v) for v in targets[k]["values"])
                       for k in rows.keys() & ref)
        denominator = len(ref) + len(rows)
        snapshots[step] = 2 * matching / denominator if denominator else 1.0
    calls = trace["calls"]
    tokens = Counter()
    for call in calls:
        usage = call.get("usage", {})
        tokens["input"] += usage.get("prompt_tokens", 0)
        tokens["output"] += usage.get("completion_tokens", 0)
        if call["model"] != LOCAL:
            tokens["cloud_input"] += usage.get("prompt_tokens", 0)
            tokens["cloud_output"] += usage.get("completion_tokens", 0)
            tokens["cloud_calls"] += 1
    notices = []
    for review in trace["reviewed"]:
        key = review["fact"]["key"]
        if key not in targets:
            continue
        values = targets[key]["values"]
        before = review["fact"]["value"]
        answer = review["answer"] or {}
        after = answer.get("value") if review["accepted"] else None
        notices.append({"key": key, "reason": review["reason"], "before": before, "after": after,
                        "model": calls[review["call"]]["model"], "usage": calls[review["call"]].get("usage", {}),
                        "before_correct": any(eq(before, a) for a in values),
                        "after_correct": any(eq(after, a) for a in values)})
    stale = sum(ref not in known for item in artifacts.values() for ref in refs_of(item))
    return {
        "mode": trace["mode"], "case": directory.name, "success": all(
            fields[k]["value"] and fields[k]["evidence"] for k in rubric["critical"] if k in fields
        ) and all(unresolved.values()) and all(docs.values()) and all(coverage.values()) and all(relations.values()),
        "fields": fields, "critical": rubric["critical"], "documents": docs, "coverage": coverage, "graph": relations, "unresolved": unresolved,
        "snapshots": snapshots, "memory_f1": sum(snapshots.values()) / len(CHECKS), "stale_refs": stale,
        "calls": len(calls), "tokens": dict(tokens), "reviews": notices,
        "model_seconds": sum(call.get("seconds", 0) for call in calls),
    }


def replay(trace, invalidate):
    events, rows = [], []
    facts = Facts(rows, events, invalidate=invalidate)
    observed = []
    for event in trace["events"]:
        if event["type"] == "accept":
            facts.accept(event["fact"])
        elif event["type"] == "artifact":
            observed.append(event)
    stale_refs = {ref for event in observed for ref in event["refs"] if ref not in facts.active()}
    return {"active": len(facts.active()), "revision_count": sum(e["type"] == "revision" for e in events),
            "invalidated_dependents": sorted({ref for e in events if e["type"] == "revision" for ref in e["invalidated"]
                                              if ref != e["old"]}),
            "affected_artifact_versions": sum(bool(stale_refs.intersection(e["refs"])) for e in observed)}


def evaluate(out):
    rubric = load(GOLD)
    planned = len(load(SNAPSHOT))
    rows, ablation = [], []
    for path in trace_files(out):
        trace = load(path)
        if not trace.get("completed") or path.parent.name not in rubric:
            continue
        rows.append(score(trace, rubric[path.parent.name], path.parent))
        if trace["mode"] == "mixed":
            ablation.append({"case": path.parent.name, "invalidate": replay(trace, True),
                             "keep_dependents": replay(trace, False)})
    input_rate, output_rate = CLOUD_TARIFF
    summary = {"planned": planned, "modes": {}, "cases": rows, "memory_replay": ablation}
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        t = Counter()
        for r in selected:
            t.update(r["tokens"])
        fields = [f for row in selected for f in row["fields"].values()]
        edges = [f for row in selected for f in row["graph"].values()]
        calls = sum(r["calls"] for r in selected)
        passed = sum(r["success"] for r in selected)
        summary["modes"][mode] = {
            "finished": len(selected), "passed": passed, "task_success_rate": passed / planned,
            "memory_f1": sum(r["memory_f1"] for r in selected) / max(1, len(selected)),
            "fact_accuracy": sum(r["value"] for r in fields) / max(1, len(fields)),
            "evidence_rate": sum(r["evidence"] for r in fields) / max(1, len(fields)),
            "edge_rate": sum(edges) / max(1, len(edges)),
            "input": t["input"], "output": t["output"], "total_tokens": t["input"] + t["output"],
            "cloud_tokens": t["cloud_input"] + t["cloud_output"],
            "calls": calls, "strong_call_ratio": t["cloud_calls"] / max(1, calls),
            "cost_cny": (input_rate * t["cloud_input"] + output_rate * t["cloud_output"]) / 1_000_000,
            "model_seconds": round(sum(r["model_seconds"] for r in selected), 2),
        }
    atomic(out / "summary.json", summary)
    with (out / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, ["mode", *next(iter(summary["modes"].values()))])
        writer.writeheader()
        writer.writerows({"mode": k, **v} for k, v in summary["modes"].items())
    return summary


def main():
    p = argparse.ArgumentParser(prog="python -m scitrail.course")
    sub = p.add_subparsers(dest="cmd", required=True)
    score_parser = sub.add_parser("score", help="Score v2 development runs.")
    score_parser.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(evaluate(args.out)["modes"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
