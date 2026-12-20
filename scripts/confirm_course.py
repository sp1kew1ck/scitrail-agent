"""Frozen course confirmation runner, with one provider assignment per paired case."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scitrail.agent import AgentRun, PROTOCOL, atomic
from scitrail.course import BENCH, load
from scitrail.course_v3 import INPUT, RUBRIC
from scitrail.model import CLOUD_MODEL, CLOUD_TARIFF, Ledger, Models, QuotaExhausted, parse_object
from scitrail.repository import Repository, digest
from scripts.score_course_v4 import OUTPUT

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "bench/course-repaired.freeze.json"
RUNS = Path("runs/course-repaired")
PANEL = (CLOUD_MODEL,)
MAIN_ARMS = ("small", "large", "mixed")
ARMS = {"small": ("small", True), "large": ("large", True), "mixed": ("mixed", True),
        "mixed-no-invalidation": ("mixed", False)}
# Conservative per-case allocation for one full-cloud arm, two mixed arms and a shadow check.
ENVELOPE = {CLOUD_MODEL: 63000}
TARIFF = {CLOUD_MODEL: CLOUD_TARIFF}
MAX_OUTPUT = 1150


class SharedPrefix:
    """Reuse the same model replies until a dependency revision changes the request."""

    def __init__(self, client, reference, completed_calls):
        self.client = client
        self.calls = reference["calls"]
        self.index = len(completed_calls)
        self.diverged = any(not row.get("reused_prefix") for row in completed_calls)
        self.first_possible = min((event["call_count"] for event in reference["events"]
                                   if event["type"] == "revision" and len(event["invalidated"]) > 1),
                                  default=float("inf"))

    def request(self, model, messages):
        if not self.diverged and self.index < len(self.calls):
            record = self.calls[self.index]
            if record["request_digest"] == digest([model, messages]):
                self.index += 1
                return {k: v for k, v in record.items() if k not in ("role", "stage", "visible", "request_digest")} | {
                    "answer": parse_object(record["content"]), "reused_prefix": True}
        if self.index < self.first_possible:
            raise ValueError("The control diverged before any recursive dependency invalidation.")
        self.diverged = True
        self.index += 1
        return self.client.request(model, messages)


def freeze():
    paths = {INPUT, RUBRIC, OUTPUT, * (ROOT / "scitrail").glob("*.py"),
             ROOT / "scripts/confirm_course.py", ROOT / "scripts/analyze_confirmation.py",
             ROOT / "scripts/score_course_v4.py", ROOT / "scripts/archive_course_v2.py"}
    for row in load(INPUT):
        paths.update(f for f in (BENCH / row["root"]).rglob("*") if f.is_file())
    return {"digest": digest({f.relative_to(ROOT).as_posix():
                              f.read_text(encoding="utf-8", errors="replace") for f in paths}),
            "primary_rubric": digest(load(OUTPUT)), "gold": digest(load(RUBRIC)),
            "provider_order": list(PANEL), "reservation_per_case": ENVELOPE,
            "max_output": MAX_OUTPUT, "checkpoints": [4, 9, 13],
            "protocol": PROTOCOL}


def allocate(out, cases, receipt):
    path = out / "assignments.json"
    models = {row["id"]: CLOUD_MODEL for row in cases}
    if path.is_file():
        record = load(path)
        if "trace_protocol_digest" in record:
            raise ValueError("Use a new output directory for online reruns. This directory contains the submission archive.")
        if record["freeze"] != receipt or record["models"] != models:
            raise ValueError("Assignment differs from the current freeze or case inventory.")
    else:
        atomic(path, {"freeze": receipt, "models": models})
    return models


def check_allowance(out, ledger, jobs):
    pending = {row["id"] for row, arm in jobs
               if arm in ("large", "mixed") and not (out / arm / row["id"] / "trace.json").is_file()}
    if not pending:
        return
    envelope = ENVELOPE[CLOUD_MODEL]
    required = envelope * (len(pending) - 1) + (115 * envelope + 99) // 100
    with ledger.connect() as db:
        remaining = ledger.remaining(db, CLOUD_MODEL)
    if remaining < required:
        raise QuotaExhausted(f"{len(pending)} selected cases need {required} available tokens; "
                             f"{remaining} remain for {CLOUD_MODEL}.")


def identity(repo, task, arm, provider, receipt):
    mode, invalidate = ARMS[arm]
    return digest([PROTOCOL, repo.fingerprint, task, mode, receipt["digest"], invalidate, provider, True])


def run(out, arms, workers, selected):
    receipt = load(FREEZE)
    if freeze() != receipt:
        raise ValueError("Experiment changed after freeze.")
    cases = load(INPUT)
    if selected and set(selected) - {row["id"] for row in cases}:
        raise ValueError("Requested case is outside the unified test set.")
    out.mkdir(parents=True, exist_ok=True)
    providers = allocate(out, cases, receipt)
    jobs = [(row, arm) for row in cases if not selected or row["id"] in selected for arm in arms]
    ledger = Ledger(ROOT / "private/quota.sqlite3")
    check_allowance(out, ledger, jobs)
    client = Models(ledger, max_output=MAX_OUTPUT)

    def execute(job):
        row, arm = job
        name, task = row["id"], row["task"]
        repo = Repository(BENCH / row["root"], task["revision"])
        mode, invalidate = ARMS[arm]
        execution = AgentRun(repo, task, out / arm / name, mode, client, providers[name],
                             protocol_fingerprint=receipt["digest"], invalidate=invalidate)
        if not invalidate and not execution.state.get("completed"):
            reference = load(out / "mixed" / name / "trace.json")
            if not reference.get("completed") or reference["identity"] != identity(repo, task, "mixed", providers[name], receipt):
                raise ValueError("A completed matching mixed trajectory is required for prefix replay.")
            execution.model = SharedPrefix(client, reference, execution.state["calls"])
        result = execution.run()
        if not invalidate and isinstance(execution.model, SharedPrefix) and not execution.model.diverged:
            if len(result["calls"]) != len(execution.model.calls) and execution.model.index < execution.model.first_possible:
                raise ValueError("The control ended before the shared prefix had completed.")
        print(arm, name, providers[name], len(result["calls"]), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        errors = []
        futures = [(job, pool.submit(execute, job)) for job in jobs]
        for (row, arm), future in futures:
            try:
                future.result()
            except Exception as exc:
                errors.append((arm, row["id"], type(exc).__name__, str(exc)))
                print("RUN_FAILURE", errors[-1], flush=True)
    if errors:
        raise SystemExit(1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("freeze", "allocate", "run"))
    cli.add_argument("--out", type=Path, help="Output directory for a new online run.")
    cli.add_argument("--arm", choices=ARMS, action="append")
    cli.add_argument("--case", action="append")
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    if args.command == "freeze":
        atomic(FREEZE, freeze())
        return
    if args.out is None:
        cli.error("--out is required for run or allocate.")
    try:
        if args.command == "allocate":
            receipt = load(FREEZE)
            if freeze() != receipt:
                raise ValueError("Experiment changed after freeze.")
            args.out.mkdir(parents=True, exist_ok=True)
            print(allocate(args.out, load(INPUT), receipt))
            return
        arms = tuple(dict.fromkeys(args.arm or MAIN_ARMS))
        primary = [arm for arm in arms if ARMS[arm][1]]
        if primary:
            run(args.out, primary, args.workers, args.case)
        if "mixed-no-invalidation" in arms:
            run(args.out, ["mixed-no-invalidation"], args.workers, args.case)
    except (ValueError, QuotaExhausted) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
