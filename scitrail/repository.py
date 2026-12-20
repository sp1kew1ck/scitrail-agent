"""Read-only, commit-addressed repository tools used by all agent roles."""
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

TEXT = {".py", ".yaml", ".yml", ".json", ".toml", ".md", ".rst", ".txt", ".ini", ".cfg", ".sh", ".ps1"}
SKIP = {".git", ".venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache"}
LEVELS = {"static": 0, "metadata": 0, "config_observation": 1, "executed": 2}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class Repository:
    def __init__(self, root, revision=None, *, git_revision=False):
        self.root = Path(root).resolve(strict=True)
        self.git_revision = git_revision
        self.files = {}
        self.symbols = {}
        names = (self.git("ls-tree", "-rz", "--name-only", revision).split("\0") if git_revision
                 else (p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()))
        for name in sorted(set(names)):
            path = Path(name)
            if path.suffix.lower() not in TEXT or SKIP.intersection(path.parts):
                continue
            if git_revision:
                raw = self.git("show", f"{revision}:{name}")
            else:
                local = self.root / path
                if local.resolve().is_relative_to(self.root) and local.stat().st_size <= 1_000_000:
                    raw = local.read_text(encoding="utf-8", errors="replace")
                else:
                    continue
            if len(raw) <= 1_000_000:
                self.files[name] = raw.splitlines()
        self.fingerprint = digest(self.files)
        self.revision = revision or self.fingerprint

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                              capture_output=True, encoding="utf-8", errors="replace").stdout

    def list_files(self, prefix="", limit=28):
        names = [p for p in self.files if p.startswith(prefix)]
        return {"paths": names[:limit], "total": len(names), "prefix": prefix}

    def read_file(self, path, start=1, end=None):
        if path not in self.files:
            raise ValueError("Path is absent from the indexed snapshot.")
        lines = self.files[path]
        if not isinstance(start, int) or start < 1 or start > len(lines):
            raise ValueError("Invalid starting line.")
        if end is not None and (not isinstance(end, int) or end < start):
            raise ValueError("Invalid ending line.")
        requested_end = min(len(lines), end if end is not None else start + 27)
        excerpts = []
        for number in range(start, min(requested_end, start + 39) + 1):
            line = f"{number}: {lines[number-1]}"
            if excerpts and sum(len(x) + 1 for x in excerpts) + len(line) > 1600:
                break
            excerpts.append(line[:1600] + (" … [line truncated]" if len(line) > 1600 else ""))
        stop = start + len(excerpts) - 1
        return {"kind": "source", "revision": self.revision, "path": path, "start": start, "end": stop,
                "next_line": stop + 1 if stop < len(lines) else None, "text": "\n".join(excerpts)}

    def search(self, query, prefix="", symbols=False):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Provide a nonempty text or symbol query.")
        term = query.strip().lower()[:140]
        words = set(re.findall(r"\w+", term))
        hits = []
        for path, lines in self.files.items():
            if not path.startswith(prefix):
                continue
            if symbols and path.endswith(".py"):
                if path not in self.symbols:
                    try:
                        tree = ast.parse("\n".join(lines))
                        positions = [(n.lineno, n.name) for n in ast.walk(tree)
                                     if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
                    except SyntaxError:
                        positions = list(enumerate(lines, 1))
                    self.symbols[path] = positions
                positions = self.symbols[path]
            else:
                positions = enumerate(lines, 1)
            for n, line in positions:
                low = line.lower()
                overlap = len(words.intersection(re.findall(r"\w+", low)))
                if term in low or overlap >= max(1, len(words) - 1) and len(words) >= 2:
                    hits.append((-(100 if term in low else overlap), path, n, line.strip()[:165]))
        return [{"path": path, "line": n, "match": line} for _, path, n, line in sorted(hits)[:12]]

    def launch_sites(self, path):
        """Locate generic execution and argument-processing sites in a Python file."""
        if not path.endswith(".py") or path not in self.files:
            return []
        try:
            tree = ast.parse("\n".join(self.files[path]))
        except SyntaxError:
            return []
        sites = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name in {"parse_args", "parse_known_args", "exec"}:
                    sites.add(node.lineno)
            if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
                sites.add(node.lineno)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sites.update(d.lineno for d in node.decorator_list)
        return sorted(sites)[:4]

    def direct_calls(self, path, symbol):
        """Find runtime call expressions to a named symbol within the requested source."""
        if not path.endswith(".py") or path not in self.files:
            return []
        try:
            tree = ast.parse("\n".join(self.files[path]))
        except SyntaxError:
            return []
        target = symbol.rsplit(".", 1)[-1]
        return sorted({node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
                       and getattr(node.func, "attr", getattr(node.func, "id", "")) == target})

    def outline(self, path):
        if not path.endswith(".py") or path not in self.files:
            return []
        try:
            tree = ast.parse("\n".join(self.files[path]))
        except SyntaxError:
            return []
        areas = []
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                label = node.name
            elif isinstance(node, (ast.If, ast.While)):
                label = ast.unparse(node.test)
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                label = ", ".join(ast.unparse(target) for target in node.targets) + " = " + ast.unparse(node.value.func)
            else:
                continue
            areas.append({"line": node.lineno, "end": node.end_lineno, "label": label[:95]})
        return areas[:24]
