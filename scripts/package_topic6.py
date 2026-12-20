"""Package a verified Topic 6 archive and the final report for submission."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = re.compile(
    rb"(?i)(?:sk-(?:proj-|ws-)?[a-z0-9_-]{16,}|gh[pousr]_[a-z0-9]{30,}|"
    rb"[a-z]:[/\\]{1,2}(?:users|loong)[/\\])"
)


def package(archive, report, output):
    subprocess.run([sys.executable, "-m", "scitrail", "experiment", "verify", "--out", str(archive)],
                   cwd=ROOT, check=True)
    summary = json.loads((archive / "summary.json").read_text(encoding="utf-8"))
    if len(summary["paired_cases"]) != 15 or len(summary["arms"]) != 3:
        raise ValueError("Packaging requires a complete paired experiment.")
    if not report.is_file() or report.suffix.lower() != ".docx":
        raise ValueError("Provide the final Word report.")
    listing = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8")
    files = {}
    for name in filter(None, listing.split("\0")):
        path = Path(name)
        if path.parts[0] in {".agents", "runs"}:
            continue
        files[Path("code") / path] = ROOT / path
    historical = ROOT / "runs" / "historical-small"
    for source_root, target in ((historical, "historical-small"), (archive, "topic6")):
        for path in source_root.rglob("*"):
            if path.is_file():
                rel = path.relative_to(source_root)
                if all(not part.startswith(".") for part in rel.parts) and path.suffix != ".tmp":
                    files[Path("code", "runs", target) / rel] = path
    for name, path in files.items():
        if path.suffix.lower() in {".json", ".csv", ".md", ".log", ".txt", ".py", ".mmd", ".toml"}:
            match = PRIVATE.search(path.read_bytes())
            if match:
                raise ValueError(f"Found a credential-like value or a private absolute path in {name}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive_file:
        for name, path in sorted(files.items()):
            archive_file.write(path, name.as_posix())
        archive_file.write(report, "Scitrail-Agent-个人技术报告.docx")
    with ZipFile(temporary) as archive_file:
        if archive_file.testzip() is not None:
            raise ValueError("ZIP integrity check failed.")
    temporary.replace(output)
    print(f"Packaged {len(files) + 1} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package(args.archive.resolve(), args.report.resolve(), args.out.resolve())
