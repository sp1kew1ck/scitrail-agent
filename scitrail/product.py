"""Analyze a repository or run the reproducible course experiment."""
import argparse
import json
import subprocess
from pathlib import Path

from .agent import AgentRun
from .audit import AuditedRun
from .local import LocalModel, StopRun, endpoint, preflight
from .model import LOCAL
from .repository import Repository, digest


def main():
    parser = argparse.ArgumentParser(prog="scitrail")
    commands = parser.add_subparsers(dest="action", required=True)
    analyze = commands.add_parser("analyze", help="Trace a Python repository and generate four documents.")
    analyze.add_argument("--repo", type=Path, required=True)
    analyze.add_argument("--revision")
    analyze.add_argument("--out", type=Path, required=True)
    analyze.add_argument("--task", type=Path)
    analyze.add_argument("--cwd")
    analyze.add_argument("--audit", choices=("on", "off"), default="on")
    analyze.add_argument("argv", nargs=argparse.REMAINDER)
    experiment = commands.add_parser("experiment", help="Run, score or verify the benchmark.")
    experiment.add_argument("operation", choices=("run", "score", "verify", "history"))
    experiment.add_argument("--out", type=Path, required=True)
    experiment.add_argument("--case", action="append")
    experiment.add_argument("--arm", action="append", choices=("mini", "original", "audited"))
    experiment.add_argument("--resume", action="store_true")
    experiment.add_argument("--workers", type=int, default=1, help="Concurrent cases, up to the model server slot count.")
    args = parser.parse_args()
    if args.action == "experiment":
        from .experiment import experiment_main
        return experiment_main(args)

    task = json.loads(args.task.read_text(encoding="utf-8-sig")) if args.task else {}
    if args.out.resolve().is_relative_to(args.repo.resolve()):
        parser.error("--out must be outside the analyzed repository")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be empty. Use experiment run --resume for a recorded batch.")
    revision = task.get("revision")
    if args.revision:
        revision = subprocess.run(
            ["git", "-C", str(args.repo), "rev-parse", "--verify", "--end-of-options", args.revision + "^{commit}"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    repo = Repository(args.repo, revision, git_revision=bool(args.revision))
    if not repo.files:
        parser.error("No supported readable files in repository snapshot")
    argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    task.update(revision=repo.revision, argv=argv or task.get("argv", []), cwd=args.cwd or task.get("cwd", "."))
    url = endpoint()
    preflight(url)
    args.out.mkdir(parents=True, exist_ok=True)
    client = LocalModel(url, args.out / "requests.json")
    controller = AuditedRun if args.audit == "on" else AgentRun
    run = controller(repo, task, args.out, "small", client, LOCAL,
                     protocol_fingerprint=digest(["topic6", args.audit]))
    try:
        result = run.run()
    except StopRun as stop:
        run.finalize(stop.status)
        run.save()
        result = run.state
    print(json.dumps({"status": result.get("status", "completed"), "checkpoints": len(result["steps"]),
                      "artifacts": sorted(result["artifacts"]), "out": str(args.out)}, ensure_ascii=False))
