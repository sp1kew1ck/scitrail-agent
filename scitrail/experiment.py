"""Freeze, run and score the paired Topic 6 experiment."""
import csv
import hashlib
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from .agent import AgentRun, atomic
from .artifacts import FILES, publish
from .audit import PENDING, AuditedRun
from .baseline import run_baseline
from .course import active, load
from .course_v3 import score_case
from .grading import review_case
from .local import BUDGET, LocalModel, StopRun, endpoint, model_id, preflight
from .repository import Repository, digest

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
ARMS = ("mini", "original", "audited")
INPUT = BENCH / "course-v3.json"
RUBRIC = BENCH / "course-v3-gold.json"
RULES = BENCH / "course-v4-primary.json"
PROTOCOL = "topic6-v1"


@cache
def snapshot(root, revision):
    return Repository(BENCH / root, revision)


def suite():
    return load(INPUT)


def file_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze(cases, *, model=None, deployment=None, workers=None):
    runtime = {path.name: digest(path.read_text(encoding="utf-8-sig"))
               for path in sorted((ROOT / "scitrail").glob("*.py"))}
    return {"protocol": PROTOCOL, "model": model, "deployment": deployment, "workers": workers,
            "budget": BUDGET, "baseline_version": "3.1.0",
            "input": digest(cases), "gold": digest(load(RUBRIC)), "rules": digest(load(RULES)),
            "requirements": digest((ROOT / "uv.lock").read_text(encoding="utf-8")),
            "runtime": digest(runtime), "snapshots": {
                case["id"]: snapshot(case["root"], case["task"]["revision"]).fingerprint for case in cases}}


def run_case(case, arm, output, receipt, url, resume=False):
    task = case["task"]
    repo = snapshot(case["root"], task["revision"])
    output.mkdir(parents=True, exist_ok=True)
    identity = digest([receipt, case["id"], arm])
    receipt_path = output / "result.json"
    binding = output / "identity.json"
    if binding.exists() and load(binding) != identity:
        raise ValueError(f"Different experiment identity at {arm}/{case['id']}.")
    if receipt_path.exists():
        verify_case(output, identity, task, receipt)
        return load(receipt_path)["status"]
    if binding.exists() and not resume:
        raise ValueError(f"Interrupted run at {arm}/{case['id']}. Use --resume.")
    if not binding.exists():
        atomic(binding, identity)
    requests = output / "requests.json"
    previous_seconds = 0
    if requests.exists():
        previous_seconds = max((row["started_at_seconds"] + row.get("seconds", 0)
                                for row in load(requests)), default=0)
        archive = output / "interrupted"
        archive.mkdir(exist_ok=True)
        for filename in ("trace.json", "mini-trajectory.json", *FILES.values(), "facts.json"):
            source = output / filename
            if source.exists():
                shutil.move(source, archive / f"{len(load(requests))}-{filename}")
    client = LocalModel(url, requests, receipt["budget"], previous_seconds, model=receipt["model"])
    if arm == "mini":
        state = run_baseline(repo, task, output, client, identity)
    else:
        controller = AuditedRun if arm == "audited" else AgentRun
        run = controller(repo, task, output, "small", client, receipt["model"], protocol_fingerprint=identity)
        try:
            state = run.run()
        except StopRun as stop:
            run.state["stop_reason"] = str(stop)
            run.finalize(stop.status)
            run.save()
            state = run.state
    tracked = ("trace.json", "requests.json", "facts.json", "mini-trajectory.json", *FILES.values())
    atomic(receipt_path, {"identity": identity, "case": case["id"], "arm": arm,
                          "status": state["status"], "elapsed_seconds": client.elapsed(),
                          "files": {name: file_digest(output / name) for name in tracked if (output / name).is_file()}})
    return state["status"]


def verify_case(directory, identity, task, receipt):
    result = load(directory / "result.json")
    trace = load(directory / "trace.json")
    facts = load(directory / "facts.json")
    requests = load(directory / "requests.json")
    if (result["identity"] != identity or trace["protocol_fingerprint"] != identity
            or load(directory / "identity.json") != identity or trace["case"] != task
            or trace["status"] != result["status"]
            or facts != {name: trace[name] for name in ("facts", "evidence")}):
        raise ValueError(f"Inconsistent run metadata: {directory.name}")
    manifest = result["files"]
    for name in ("trace.json", "requests.json", "facts.json", "mini-trajectory.json", *FILES.values()):
        if (directory / name).is_file() != (name in manifest):
            raise ValueError(f"File inventory mismatch: {name}")
        if name in manifest and file_digest(directory / name) != manifest[name]:
            raise ValueError(f"Artifact digest mismatch: {name}")
    if (len(requests) > receipt["budget"]["requests"] or any(
            record["number"] != index or record["status"] == "pending"
            or (record["status"] == "ok" and record["served_model"] != receipt["model"])
            for index, record in enumerate(requests, 1))):
        raise ValueError(f"Model ledger mismatch: {directory.name}")
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        refs = {value["ref"]: value for value in active(trace["facts"]).values()}
        publish(folder, task, trace["artifacts"], refs, trace["evidence"])
        for filename in FILES.values():
            if (folder / filename).is_file() != ((directory / filename).is_file()):
                raise ValueError(f"Republished file list differs: {filename}")
            if (folder / filename).is_file() and (
                    (folder / filename).read_text(encoding="utf-8")
                    != (directory / filename).read_text(encoding="utf-8")):
                raise ValueError(f"Republished artifact differs: {filename}")
    return result, trace, requests


def score_row(case, arm, output, result, trace, requests, gold, rules):
    repo = snapshot(case["root"], case["task"]["revision"])
    grade = review_case(trace, gold, rules, output, repo)
    detail = score_case(trace, gold, output)
    item_status = Counter(row["status"] for row in grade["primary"].values())
    sections_pending = sum(section["text"] == PENDING for artifact in trace["artifacts"].values()
                           for section in artifact.get("sections", []))
    verified_docs = grade["documents"]
    row = {
        "case": case["id"], "arm": arm, "status": result["status"],
        "core_pass": int(grade["task_success"]),
        "delivery_pass": int(grade["task_success"] and all(verified_docs[name]
                             for name in ("overview", "runbook", "code_notes"))),
        "four_artifact_pass": int(grade["task_and_delivery"]),
        "supported": item_status["supported"], "behaviors": len(grade["primary"]),
        "incorrect": item_status["conflicting_or_wrong_value"],
        "insufficient": item_status["insufficient_evidence"], "missing": item_status["missing"],
        **{name: int(verified_docs[name]) for name in FILES},
        **{name + "_coverage": int(grade["coverage"].get(name, False)) for name in FILES},
        "graph_relations": sum(grade["graph"].values()), "graph_targets": len(grade["graph"]),
        "method_supported": sum(all(item.values()) for item in detail["method_items"]),
        "method_total": len(detail["method_items"]),
        "pending_sections": sections_pending, "calls": len(requests),
        "responses": sum(request["status"] == "ok" for request in requests),
        "input_tokens": sum((request.get("usage") or {}).get("prompt_tokens", 0) for request in requests),
        "output_tokens": sum((request.get("usage") or {}).get("completion_tokens", 0) for request in requests),
        "elapsed_seconds": result["elapsed_seconds"],
    }
    return row, grade


def collect(output, cases, receipt):
    rows, grades = [], {}
    gold, rules = load(RUBRIC), load(RULES)
    for case in cases:
        for arm in ARMS:
            directory = output / arm / case["id"]
            if not (directory / "result.json").exists():
                continue
            identity = digest([receipt, case["id"], arm])
            result, trace, requests = verify_case(directory, identity, case["task"], receipt)
            row, detail = score_row(case, arm, directory, result, trace, requests, gold[case["id"]], rules[case["id"]])
            rows.append(row)
            grades[f"{arm}/{case['id']}"] = detail
    return rows, grades


def summarize(rows):
    summary = {}
    common = set.intersection(*({row["case"] for row in rows if row["arm"] == arm} for arm in ARMS))
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm and row["case"] in common]
        if not subset:
            continue
        summary[arm] = {"cases": len(subset), "states": dict(Counter(row["status"] for row in subset)),
                        **{key: sum(row[key] for row in subset)
                           for key in subset[0] if key not in ("case", "arm", "status")},
                        "mean_seconds": round(mean(row["elapsed_seconds"] for row in subset), 2)}
    return {"paired_cases": sorted(common), "arms": summary}


def draw_chart(output, summary):
    rows = summary["arms"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 260">',
           '<rect width="780" height="260" fill="white"/>',
           '<g font-family="sans-serif" font-size="16" fill="#142838">',
           '<text x="24" y="30" font-size="21">Paired comparison</text>',
           '<text x="150" y="62">Task delivery</text><text x="455" y="62">Mean total tokens per case</text>']
    cap = max(((row["input_tokens"] + row["output_tokens"]) / row["cases"] for row in rows.values()), default=1) or 1
    for index, (arm, row) in enumerate(rows.items()):
        y = 83 + index * 51
        delivery = row["delivery_pass"] / row["cases"]
        tokens = (row["input_tokens"] + row["output_tokens"]) / row["cases"]
        svg.extend([
            f'<text x="24" y="{y+17}">{escape(arm)}</text>',
            f'<rect x="150" y="{y}" width="{delivery*190:.1f}" height="23" fill="#2c6382"/>',
            f'<text x="351" y="{y+17}">{row["delivery_pass"]}/{row["cases"]}</text>',
            f'<rect x="455" y="{y}" width="{tokens/cap*190:.1f}" height="23" fill="#39765f"/>',
            f'<text x="656" y="{y+17}">{tokens:,.0f}</text>',
        ])
    svg.append("</g></svg>")
    (output / "quality-cost.svg").write_text("\n".join(svg), encoding="utf-8")


def history(output, cases):
    gold, rules = load(RUBRIC), load(RULES)
    result = []
    for case in cases:
        directory = output / case["id"]
        trace = load(directory / "trace.json")
        if trace["case"] != case["task"]:
            raise ValueError("Historical task does not match the imported input.")
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            refs = {value["ref"]: value for value in active(trace["facts"]).values()}
            publish(folder, trace["case"], trace["artifacts"], refs, trace["evidence"])
            for filename in FILES.values():
                previous, rendered = directory / filename, folder / filename
                if previous.exists() != rendered.exists() or (previous.exists() and
                        previous.read_text(encoding="utf-8") != rendered.read_text(encoding="utf-8")):
                    raise ValueError(f"Historical artifact differs: {case['id']}/{filename}")
        row, _ = score_row(case, "historical_small", directory, {"status": "historical",
                           "elapsed_seconds": sum(call.get("seconds", 0) for call in trace["calls"])},
                           trace, [{**call, "status": "ok"} for call in trace["calls"]],
                           gold[case["id"]], rules[case["id"]])
        result.append(row)
    print(json.dumps({"cases": len(result), "delivery": sum(row["delivery_pass"] for row in result),
                      "four_artifacts": sum(row["four_artifact_pass"] for row in result)}, ensure_ascii=False))


def experiment_main(args):
    cases = suite()
    names = {case["id"] for case in cases}
    if args.case and set(args.case) - names:
        raise SystemExit(f"Unknown cases: {sorted(set(args.case) - names)}")
    if args.operation == "history":
        return history(args.out, cases)

    output = args.out
    freeze_path = output / "experiment.json"
    if args.operation == "run":
        url = endpoint()
        model = model_id()
        deployment = preflight(url, model)
        if deployment.get("n_ctx", BUDGET["context"]) < BUDGET["context"]:
            raise SystemExit(f"The model must provide at least {BUDGET['context']} context tokens.")
        receipt = freeze(cases, model=model, deployment=deployment, workers=args.workers)
        output.mkdir(parents=True, exist_ok=True)
        if freeze_path.exists():
            if load(freeze_path) != receipt:
                raise SystemExit("Frozen inputs or runtime differ. Choose a new output directory.")
            if not args.resume:
                raise SystemExit("Experiment already exists. Use --resume to continue.")
        else:
            atomic(freeze_path, receipt)
        selected = set(args.arm or ARMS)
        jobs = [(case, arm) for index, case in enumerate(cases)
                if not args.case or case["id"] in args.case
                for arm in ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]
                if arm in selected]

        def execute(job):
            case, arm = job
            directory = output / arm / case["id"]
            print(f"START {arm}/{case['id']}", flush=True)
            status = run_case(case, arm, directory, receipt, url, args.resume)
            print(f"END   {arm}/{case['id']} {status}", flush=True)
            return status

        # Exercise the same transport and metric on the first scheduled jobs.
        # Each job writes only to its own directory and request ledger.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            statuses = list(pool.map(execute, jobs))
        if any(status in {"model_mismatch", "missing_usage", "transport_error"} for status in statuses):
            raise SystemExit("One or more runs ended with a model service error. See their request ledgers.")
        return

    receipt = load(freeze_path)
    current = freeze(cases)
    if any(receipt[key] != current[key] for key in ("protocol", "input", "gold", "rules", "snapshots")):
        raise SystemExit("Archive does not match current task inputs, snapshots or rubrics.")
    rows, grades = collect(output, cases, receipt)
    if not rows:
        raise SystemExit("No finished traces to score.")
    summary = summarize(rows)
    if args.operation == "score":
        with (output / "case-scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        atomic(output / "details.json", grades)
        atomic(output / "summary.json", summary)
        draw_chart(output, summary)
    print(f"Verified {len(rows)}/{len(cases)*len(ARMS)} finished runs, {len(summary['paired_cases'])} paired cases.")
