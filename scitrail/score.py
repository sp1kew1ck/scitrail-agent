"""Deterministic scoring of archived facts, evidence, docs, and intermediate states."""

import json
import re
from collections import Counter
from pathlib import Path

from .bench import BENCH, STEPS, load_cases, probe
from .engine import GRAPH, RENDER_FILES, SNAPSHOTS, compact, json_write, ref
from .model import LOCAL

BASELINE = {
    "nano": {
        "entry": "train.py", "data": "memmap", "preprocess": "encode", "batch": "batch,time",
        "model": "GPT", "forward": "causal_attention", "loss": "cross_entropy",
        "loop": "AdamW", "output": "out-shakespeare-char/ckpt.pt", "method": "active,active",
    },
    "wlm": {
        "entry": "main.py", "data": "Corpus", "preprocess": "batchify", "batch": "time,batch",
        "model": "RNNModel", "forward": "recurrent", "loss": "NLLLoss",
        "loop": "manual_sgd", "output": "model.pt", "method": "inactive,inactive",
    },
    "pyg": {
        "entry": "examples/gcn.py", "data": "Planetoid", "preprocess": "NormalizeFeatures", "batch": "nodes,features",
        "model": "GCN", "forward": "message_passing", "loss": "cross_entropy",
        "loop": "Adam", "output": "stdout", "method": "active,active",
    },
}
CRITICAL = (
    "entry", "config", "data", "model", "forward", "loss", "method", "launch",
)
EDGES = (("batch", "model"), ("model", "forward"), ("loss", "loop"))

ANCHORS = {
    "nano": {
        "data": ("np.memmap",), "model": ("GPT(gptconf)", "class GPT(", "Block(config)"),
        "forward": ("is_causal=True", "masked_fill"), "loss": ("F.cross_entropy",),
        "method": ("is_causal=True", "masked_fill", "wte.weight ="),
    },
    "wlm": {
        "data": ("data.Corpus", "class Corpus"), "model": ("model = TransformerModel", "model = RNNModel"),
        "forward": ("self.rnn(", "src_mask", "generate_square"),
        "loss": ("nn.NLLLoss", "criterion(output"),
        "method": ("decoder.weight = self.encoder.weight", "generate_square", "model = RNNModel", "model = TransformerModel",
                   "if tie_weights"),
    },
    "pyg": {
        "data": ("dataset = Planetoid",), "model": ("class GCN(", "model = GCN("),
        "forward": ("self.conv1(", "self.propagate"), "loss": ("F.cross_entropy",),
        "method": ("normalize=not args.use_gdc", "self.propagate"),
    },
}

SYMBOL_ALIASES = {
    "np.memmap": "memmap",
    "numpy.memmap": "memmap",
    "f.cross_entropy": "cross_entropy",
    "torch.nn.functional.cross_entropy": "cross_entropy",
    "nn.nllloss": "nllloss",
    "torch.nn.nllloss": "nllloss",
}


def load_gold():
    return json.loads((BENCH / "gold.json").read_text(encoding="utf-8"))


def expected(case, gold):
    return BASELINE[case.family] | gold[case.id] | {"launch": "config_probe"}


def equal(a, b):
    if type(a) is str and type(b) is str:
        a, b = a.lower(), b.lower()
        a = SYMBOL_ALIASES.get(a.strip(), a)
        if "," in b:
            a, b = re.sub(r"\s+", "", a), re.sub(r"\s+", "", b)
        return a.strip() == b.strip()
    return type(a) is type(b) and a == b


def evidence_check(case, key, row, citations):
    pieces = [citations[t] for t in row["evidence"] if t in citations]
    if not pieces or len(pieces) != len(row["evidence"]):
        return False
    paths = {p["path"] for p in pieces}
    source = [p for p in pieces if p.get("url")]
    if key == "entry":
        return any(p["path"] in (case.argv[0], "README.md") for p in source)
    if key == "config":
        return "probe" in paths or any(case.focus in p["text"] or "overrides" in p["text"] for p in source)
    if key == "launch":
        return "probe" in paths and probe(case)["level"] == row["value"]
    if key == "method" and "paper" not in paths:
        return False
    terms = ANCHORS[case.family].get(key)
    if terms:
        return any(t in p["text"] for t in terms for p in source)
    return bool(source)


def stage_f1(rows, scope, values, step):
    keys = {key for _, key, _ in STEPS[:step] if key}
    expected_rows = {(scope, k, compact(values[k])) for k in keys}
    actual_rows = {
        (r["scope"], r["key"], compact(values[r["key"]] if r["key"] in values and equal(r["value"], values[r["key"]]) else r["value"]))
        for r in rows if r["state"] == "verified"
    }
    denominator = len(expected_rows) + len(actual_rows)
    return 2 * len(expected_rows & actual_rows) / denominator if denominator else 1.0


def diff_docs(directory, trace, rows):
    active = {ref(r) for r in rows.values()}
    stale = {}
    malformed_values = {}
    for f in RENDER_FILES:
        if not (directory / f).exists():
            stale[f] = ["missing"]
            continue
        body = (directory / f).read_text(encoding="utf-8")
        refs = re.findall(r"\b[a-z_]+@\d+\b", body)
        old = sorted(set(refs) - active)
        if old:
            stale[f] = old
        required = {
            "overview.md": CRITICAL,
            "runbook.md": ("entry", "config", "launch"),
            "code_notes.md": ("model", "forward", "loss", "method"),
            "architecture.mmd": ("entry", "config", "data", "model", "forward", "loss"),
        }[f]
        for key in required:
            row = rows.get(key)
            if row and ref(row) not in refs:
                malformed_values.setdefault(f, []).append(f"missing {ref(row)}")
        for key, row in rows.items():
            version = ref(row)
            if version not in refs:
                continue
            field_lines = [
                line for line in body.splitlines()
                if version in line and (line.startswith(f"- {key} =") or f'{key}["' in line)
            ]
            value = str(row["value"]).replace("\n", " ").strip()
            expected = f"{key}: {value} [{version}]" if f.endswith(".mmd") else f"{key} = {value} [{version}]"
            if any(expected not in line for line in field_lines):
                malformed_values.setdefault(f, []).append(version)
    graph = (directory / "architecture.mmd").read_text(encoding="utf-8") if (directory / "architecture.mmd").is_file() else ""
    edges = re.findall(r"^  (\w+) --> (\w+)$", graph, re.M)
    expected = set(zip(GRAPH, GRAPH[1:]))
    actual = set(edges)
    graph_f1 = 2 * len(actual & expected) / (len(expected) + len(actual))
    runbook = (directory / "runbook.md").read_text(encoding="utf-8") if (directory / "runbook.md").exists() else ""
    return stale, malformed_values, all(edge in actual for edge in EDGES), graph_f1, runbook


def score_case(directory, case, gold):
    trace = json.loads((directory / "trace.json").read_text(encoding="utf-8"))
    values = expected(case, gold)
    last = trace["steps"][-1]["memory"]
    rows = {r["key"]: r for r in last["history"] if r["state"] == "verified"}
    field = {
        key: key in rows and rows[key]["scope"] == case.scope
        and equal(rows[key]["value"], value)
        and evidence_check(case, key, rows[key], trace["evidence"])
        for key, value in values.items()
    }
    stale, malformed, edges_ok, graph_f1, runbook = diff_docs(directory, trace, rows)
    launch_ok = case.command in runbook and "config_probe" in runbook
    snapshots = {
        s["step"]: stage_f1(s["memory"]["history"], case.scope, values, s["step"])
        for s in trace["steps"] if s["step"] in SNAPSHOTS
    }
    tokens = {}
    total_calls = 0
    for stage in trace["steps"]:
        for call in stage["calls"]:
            m, u = call["model"], call.get("usage") or {}
            item = tokens.setdefault(m, {"input": 0, "output": 0, "total": 0, "cached_input": 0, "calls": 0, "seconds": 0,
                                        "transport_retries": 0, "usage_missing": 0})
            item["input"] += u.get("prompt_tokens", 0)
            item["output"] += u.get("completion_tokens", 0)
            item["total"] += u.get("total_tokens", u.get("prompt_tokens", 0) + u.get("completion_tokens", 0))
            item["cached_input"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            item["calls"] += 1
            item["seconds"] += call["seconds"]
            item["transport_retries"] += len(call.get("attempts", []))
            item["usage_missing"] += not u
            total_calls += 1
    return {
        "case": case.id, "family": case.family, "mode": trace["mode"],
        "success": bool(trace.get("completed")) and all(field[k] for k in CRITICAL)
            and launch_ok and edges_ok and not stale and not malformed,
        "facts": field, "critical": list(CRITICAL), "snapshots": snapshots,
        "memory_f1": sum(snapshots.values()) / len(SNAPSHOTS),
        "stale": stale, "malformed": malformed, "graph_f1": graph_f1,
        "launch_ok": launch_ok, "edges_ok": edges_ok, "calls": total_calls, "tokens": tokens,
        "signals": dict(Counter(sig for stage in trace["steps"] for sig in stage["signals"])),
        "switches": trace["switches"],
    }


def aggregate(root, split, prices=None):
    gold = load_gold()
    cases = {c.id: c for c in load_cases(split)}
    results = []
    for path in sorted(root.glob("*/*/trace.json")):
        case = cases.get(path.parent.name)
        if case and json.loads(path.read_text(encoding="utf-8")).get("completed"):
            results.append(score_case(path.parent, case, gold))
    modes = {}
    for mode in dict.fromkeys(r["mode"] for r in results):
        matching = [r for r in results if r["mode"] == mode]
        counts = {}
        for r in matching:
            for model, data in r["tokens"].items():
                counts.setdefault(model, Counter()).update(data)
        calls = sum(c["calls"] for c in counts.values())
        strong_calls = sum(c["calls"] for m, c in counts.items() if m != LOCAL)
        cost = 0.0
        if prices is not None:
            for m, c in counts.items():
                if m != LOCAL:
                    tariff = prices[m]
                    cost += ((c["input"] - c["cached_input"]) * tariff["input"]
                             + c["cached_input"] * tariff["cached_input"] + c["output"] * tariff["output"]) / 1e6
        modes[mode] = {
            "finished": len(matching), "planned": len(cases), "passed": sum(r["success"] for r in matching),
            "success_rate": sum(r["success"] for r in matching) / len(matching),
            "memory_f1": sum(r["memory_f1"] for r in matching) / len(matching),
            "all_fact_recall": sum(sum(r["facts"].values()) / len(r["facts"]) for r in matching) / len(matching),
            "graph_f1": sum(r["graph_f1"] for r in matching) / len(matching),
            "stale_refs": sum(sum(len(v) for v in r["stale"].values()) for r in matching),
            "strong_call_ratio": strong_calls / calls if calls else 0,
            "calls": calls, "tokens": counts, "equivalent_cny": cost if prices is not None else None,
            "family_passes": {family: sum(r["success"] for r in matching if r["family"] == family)
                              for family in sorted({r["family"] for r in matching})},
        }
    summary = {"split": split, "modes": modes, "cases": results}
    json_write(root / "summary.json", summary)
    return summary
