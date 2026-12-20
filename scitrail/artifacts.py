"""Structured document submission and deterministic publishing checks."""
import json
import re
from urllib.parse import quote

from .repository import LEVELS
from .claims import trusted_observation

FILES = {"overview": "overview.md", "runbook": "runbook.md",
         "architecture": "architecture.mmd", "code_notes": "code_notes.md"}
SECTIONS = {
    "overview": ("purpose", "structure", "experiment"),
    "runbook": ("setup", "configuration", "outputs"),
    "code_notes": ("implementation", "methodology"),
}
RELATIONS = {"loads", "configures", "constructs", "calls", "passes", "evaluates", "writes", "updates"}


def refs_of(artifact):
    for node in artifact.get("nodes", []):
        if node.get("ref"):
            yield node["ref"]
    for obj in artifact.get("sections", []) + artifact.get("edges", []) + artifact.get("commands", []):
        yield from obj.get("refs", [])


def validate_artifact(kind, artifact, active, task, evidence):
    def refs(obj):
        values = obj.get("refs")
        return (isinstance(values, list) and bool(values)
                and all(isinstance(x, str) and x in active for x in values))

    if kind == "architecture":
        nodes = artifact.get("nodes")
        edges = artifact.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list) or not nodes or not edges:
            raise ValueError("Graph requires nodes and edges.")
        ids = {}
        for node in nodes:
            key, label = node.get("id"), node.get("label")
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", key):
                raise ValueError("Use short ASCII graph node IDs.")
            if key in ids or not isinstance(label, str) or not label.strip():
                raise ValueError("Use one nonempty label per unique node.")
            if "ref" in node and (node["ref"] not in active or active[node["ref"]]["key"] != node.get("role")):
                raise ValueError("Graph node role must match its active fact.")
            ids[key] = label
        for edge in edges:
            if (edge.get("from") not in ids or edge.get("to") not in ids
                    or edge.get("relation") not in RELATIONS or not refs(edge)):
                raise ValueError("Every edge needs existing nodes, a typed relation and active fact references.")
        return
    sections = artifact.get("sections")
    if not isinstance(sections, list):
        raise ValueError("Document requires sections.")
    by_id = {section.get("id"): section for section in sections}
    if len(by_id) != len(sections):
        raise ValueError("Duplicate section ID.")
    for key in SECTIONS[kind]:
        section = by_id.get(key, {})
        if not isinstance(section.get("text"), str) or not section["text"].strip() or not refs(section):
            raise ValueError(f"Section {key} requires text and active fact references.")
    if not all(refs(s) and isinstance(s.get("text"), str) for s in sections):
        raise ValueError("Every submitted section needs active references.")
    if kind != "runbook":
        return
    commands = artifact.get("commands", [])
    if not isinstance(commands, list) or task.get("argv") and not commands:
        raise ValueError("Runbook needs the supplied structured command.")
    if task.get("argv") and not any(
        cmd.get("argv") == task["argv"] and cmd.get("cwd") == task["cwd"] for cmd in commands
    ):
        raise ValueError("Preserve the supplied argv and cwd exactly.")
    for cmd in commands:
        level = cmd.get("level")
        argv = cmd.get("argv")
        if (not refs(cmd) or level not in LEVELS or not isinstance(argv, list) or not argv
                or not all(isinstance(x, str) for x in argv) or not isinstance(cmd.get("cwd"), str)):
            raise ValueError("Commands require argv, cwd, verification level and active references.")
        if LEVELS[level] > 0 and not any(
            trusted_observation(row) and row.get("argv") == argv and row.get("cwd") == cmd["cwd"]
            and LEVELS.get(row.get("level"), 0) >= LEVELS[level]
            for ref in cmd["refs"] for tag in active[ref]["evidence"] if (row := evidence.get(tag))
        ):
            raise ValueError("That verification level requires an observation for this exact command.")


def mermaid_label(value):
    return (str(value).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
            .replace(">", "&gt;").replace("|", "&#124;").replace("[", "&#91;").replace("]", "&#93;")
            .replace("\r", " ").replace("\n", " "))


def publish(output, task, artifacts, active, evidence):
    def locations(tags):
        result = []
        for tag in tags:
            row = evidence[tag]
            if row.get("path"):
                location = f'{row["path"]}#L{row["start"]}-L{row["end"]}'
                url = task.get("source_url")
                base = task.get("source_subdir", "").strip("/")
                upstream = "/".join(part for part in (base, row["path"]) if part)
                anchor = f'#L{row["start"]}-L{row["end"]}'
                link = f'{url}/blob/{row["revision"]}/{quote(upstream)}{anchor}'
                result.append(f'[{location}]({link})' if url else f'`{location}`')
            else:
                result.append(tag)
        return ", ".join(dict.fromkeys(result))

    def sources(refs):
        return locations(tag for ref in refs for tag in active[ref]["evidence"])

    for kind, filename in FILES.items():
        artifact = artifacts.get(kind)
        if not artifact or any(ref not in active for ref in refs_of(artifact)):
            continue
        if kind == "architecture":
            lines = ["flowchart TD"]
            for node in artifact["nodes"]:
                fact = active.get(node.get("ref"))
                label = f'{node["role"]}: {fact["value"]}' if fact else node["label"]
                lines.append(f'  {node["id"]}["{mermaid_label(label)}"]')
            for edge in artifact["edges"]:
                condition = mermaid_label(edge.get("condition", ""))
                lines += [f'  %% {", ".join(edge["refs"])}: {sources(edge["refs"])}',
                          f'  {edge["from"]} -->|{edge["relation"]} {condition}| {edge["to"]}']
        else:
            lines = [f"# {kind.replace('_', ' ').title()}", "", f'源码版本 `{task["revision"]}`', ""]
            for section in artifact["sections"]:
                lines += [f'## {section.get("title", section["id"])}', "", section["text"], "",
                          f'证据（{", ".join(section["refs"])}） {sources(section["refs"])}', ""]
            for cmd in artifact.get("commands", []):
                lines += [f'- 工作目录 `{cmd["cwd"]}` · 验证级别 `{cmd["level"]}`',
                          "  argv " + json.dumps(cmd["argv"], ensure_ascii=False), ""]
            paper = task.get("paper")
            if kind == "code_notes" and paper:
                lines += ["## 论文方法与目标实现", ""]
                methods = next((row for row in active.values()
                                if (row["scope"], row["key"]) == ("run", "method")), None)
                for index, item in enumerate(paper):
                    status = methods["value"][index] if methods else "unresolved"
                    lines.append(f'{index + 1}. {item["statement"]} · `{status}`')
                    if item.get("source"):
                        lines.append(f'   论文出处 {item["source"]}')
                    if methods:
                        lines.append(f'   实现证据（{methods["ref"]}） {locations(methods["mapping"][index])}')
                if methods and methods.get("reason"):
                    lines += ["", methods["reason"]]
            if kind in {"runbook", "code_notes"} and task.get("claims"):
                lines += ["", "## 目标行为核对", ""]
                for key, spec in task["claims"].items():
                    row = next((f for f in active.values() if f["scope"] == "run" and f["key"] == key), None)
                    if row:
                        value = json.dumps(row["value"], ensure_ascii=False)
                        lines.append(f'- {spec["question"]} **`{value}`** · {row["ref"]} · {sources([row["ref"]])}')
                    else:
                        lines.append(f'- {spec["question"]} 待核查。')
        (output / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
