"""Development tools for code-family adapters."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .bench import BENCH, ROOT, load_cases, probe
from .engine import MODES, run_case
from .model import CLOUD_MODEL, Ledger, Models
from .score import aggregate, load_gold, score_case


def price_file(path):
    return json.loads(path.read_text(encoding="utf-8"))["models"] if path.exists() else None


def run(args):
    if args.split == "adapter_fixtures":
        frozen = json.loads((BENCH / "frozen.json").read_text(encoding="utf-8"))
        changed = [name for name, digest in frozen.items()
                   if hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest]
        if changed:
            raise SystemExit(f"Frozen benchmark inputs changed: {changed}")
    modes = args.mode or MODES
    ledger = Ledger(args.ledger, args.limit)
    models = Models(ledger)
    cases = [c for c in load_cases(args.split) if not args.case or c.id in args.case]
    if not cases:
        raise SystemExit("No requested case belongs to this split.")
    if args.case and set(args.case) - {c.id for c in cases}:
        raise SystemExit("At least one requested case does not belong to this split.")

    def execute(case, mode, selected):
        location = args.out / mode / case.id
        trace = run_case(case, mode, location, models, selected)
        print(f"{case.id:16} {mode:8} {len(trace['steps'])} steps", flush=True)

    # Check the cloud allowance before starting a new set of cloud runs.
    for i in range(0, len(cases), args.workers):
        with ThreadPoolExecutor(max_workers=args.workers * min(2, len(modes))) as pool:
            first, next_modes = [], []
            for case in cases[i:i + args.workers]:
                if set(modes) - {"small"} and not any(
                        (args.out / mode / case.id / "trace.json").is_file()
                        for mode in modes if mode != "small"):
                    nominal_calls = (18 if "large" in modes else 0) + 3 * len({"mixed", "ablation"} & set(modes))
                    ledger.choose(nominal_calls * 4_250)
                for j, mode in enumerate(modes):
                    if j < 2:
                        first.append(pool.submit(execute, case, mode, CLOUD_MODEL))
                    else:
                        next_modes.append((case, mode, CLOUD_MODEL))
            for f in first:
                f.result()
            futures = [pool.submit(execute, *a) for a in next_modes]
            for f in futures:
                f.result()
    summary = aggregate(args.out, args.split, price_file(args.prices))
    print(json.dumps({"modes": summary["modes"], "allowance": ledger.summary()}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(prog="scitrail")
    cmds = parser.add_subparsers(dest="command", required=True)
    for cmd in ("run", "score", "aggregate", "probe"):
        p = cmds.add_parser(cmd)
        p.add_argument("--split", choices=("dev", "adapter_fixtures"), default="adapter_fixtures")
        if cmd != "probe":
            p.add_argument("--out", type=Path, required=True)
        if cmd in ("run", "probe", "score"):
            p.add_argument("--case", action="append")
        if cmd in ("run", "score"):
            p.add_argument("--mode", action="append", choices=MODES)
        if cmd in ("run", "aggregate"):
            p.add_argument("--prices", type=Path, default=BENCH / "prices.json")
        if cmd == "run":
            p.add_argument("--workers", type=int, choices=range(1, 7), default=1)
            p.add_argument("--ledger", type=Path, default=Path("private/quota.sqlite3"))
            p.add_argument("--limit", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "aggregate":
        print(json.dumps(aggregate(args.out, args.split, price_file(args.prices))["modes"], ensure_ascii=False, indent=2))
    elif args.command == "probe":
        print(json.dumps(
            {c.id: probe(c) for c in load_cases(args.split) if not args.case or c.id in args.case},
            ensure_ascii=False, indent=2,
        ))
    else:
        found = []
        for mode in args.mode or MODES:
            for case in load_cases(args.split):
                directory = args.out / mode / case.id
                if (not args.case or case.id in args.case) and (directory / "trace.json").exists():
                    found.append(score_case(directory, case, load_gold()))
        if not found:
            raise SystemExit("No matching archived trace.")
        print(json.dumps(found, ensure_ascii=False, indent=2))
