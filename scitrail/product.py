"""Public repository analysis entry point."""
import argparse
import json
import subprocess
from pathlib import Path

from .agent import AgentRun
from .model import CLOUD_MODEL, Ledger, Models
from .repository import Repository


def main():
    parser = argparse.ArgumentParser(prog="scitrail", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("analyze", "run"):
        p = commands.add_parser(name, help="Trace an experiment in a local Python repository.")
        p.add_argument("--repo", type=Path, required=True)
        p.add_argument("--revision", help="Commit-ish to analyze from the local Git object database.")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--task", type=Path, help="Optional JSON with focus, question, paper items and observations.")
        p.add_argument("--cwd", default=".")
        p.add_argument("--mode", choices=("small", "large", "mixed"), default="mixed")
        p.add_argument("--ledger", type=Path, default=Path("private/quota.sqlite3"))
        p.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    task = json.loads(args.task.read_text(encoding="utf-8")) if args.task else {}
    if args.revision:
        revision = subprocess.run(
            ["git", "-C", str(args.repo), "rev-parse", "--verify", "--end-of-options", args.revision + "^{commit}"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    else:
        revision = None
    if args.out.resolve().is_relative_to(args.repo.resolve()):
        parser.error("--out must be outside the repository analyzed")
    repo = Repository(args.repo, revision, git_revision=revision is not None)
    if not repo.files:
        parser.error("No supported readable files in repository snapshot")
    argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    task.update(revision=repo.revision, argv=argv or task.get("argv", []), cwd=args.cwd)
    ledger = Ledger(args.ledger)
    flash = CLOUD_MODEL if args.mode == "small" else ledger.choose(30_000 if args.mode == "large" else 5000)
    result = AgentRun(repo, task, args.out, args.mode, Models(ledger, max_output=1150), flash).run()
    print(json.dumps({"completed": result["completed"], "checkpoints": len(result["steps"]),
                      "artifacts": sorted(result["artifacts"]), "out": str(args.out)}, ensure_ascii=False))
