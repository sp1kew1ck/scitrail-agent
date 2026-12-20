"""Fifteen-stage runner, source-grounded revisions and artifact rendering."""

import hashlib
import json
import re
from pathlib import Path

from .bench import FAMILY_QUERIES, OPTIONS, PAPERS, PROTOCOL, ROLE_TEXT, SLOT_GUIDANCE, STEPS, SourceIndex, probe
from .model import CLOUD_MODEL, LOCAL
from .static import StaticChecks

SNAPSHOTS = (3, 6, 9, 12, 15)
MODES = ("small", "large", "mixed", "ablation")
SAME_MODEL_RETRIES = 2
DEPS = {
    "config": ("defaults",), "preprocess": ("data",), "batch": ("preprocess",),
    "model": ("config",), "forward": ("model",), "loss": ("forward",),
    "loop": ("config", "loss"), "output": ("loop",), "method": ("config", "forward"),
    "launch": ("entry", "config"),
}
GRAPH = ("entry", "config", "data", "preprocess", "batch", "model", "forward", "loss", "loop", "output")
SLOTS = {s[1] for s in STEPS if s[1]}
RENDER_FILES = ("overview.md", "runbook.md", "architecture.mmd", "code_notes.md")


def json_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def slug(val):
    return str(val).replace("\n", " ").strip()


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def ref(fact):
    return f'{fact["key"]}@{fact["version"]}'


class Memory:
    def __init__(self, scope, invalidate=True):
        self.scope, self.invalidate = scope, invalidate
        self.history, self.draft, self.notes = [], {}, []
        self.events = []

    def active(self):
        return {f["key"]: f for f in self.history if f["state"] == "verified"}

    def put(self, key, answer, step, depends=None):
        active = self.active()
        old = active.get(key)
        evidence = list(dict.fromkeys(answer["e"]))
        if old and old["value"] == answer["v"] and type(old["value"]) is type(answer["v"]):
            old["evidence"] = list(dict.fromkeys(old["evidence"] + evidence))
            if "mapping" in answer:
                old["mapping"] = answer["mapping"]
            if key in self.draft and ref(self.draft[key]) == ref(old):
                self.draft[key] = dict(old)
            return old
        version = 1 + max((row["version"] for row in self.history if row["key"] == key), default=0)
        if old:
            old["state"] = "superseded"
            self.events.append({"type": "supersede", "ref": ref(old), "step": step})
            if self.invalidate:
                self.expire({ref(old)}, step)
        active = self.active()
        deps = depends if depends is not None else DEPS.get(key, ())
        fact = {
            "scope": self.scope, "key": key, "value": answer["v"],
            "evidence": evidence, "state": "verified", "version": version, "step": step,
            "depends": [ref(active[d]) for d in deps if d in active and d != key],
        }
        self.history.append(fact)
        if "mapping" in answer:
            fact["mapping"] = answer["mapping"]
        if key not in self.draft or self.invalidate:
            self.draft[key] = dict(fact)
        self.events.append({"type": "confirm", "ref": ref(fact), "step": step})
        return fact

    def expire(self, expired, step):
        for row in self.history:
            if row["state"] == "verified" and expired.intersection(row["depends"]):
                row["state"] = "disputed"
                expired.add(ref(row))
                self.events.append({"type": "invalidate", "ref": ref(row), "step": step})
        self.draft = {k: v for k, v in self.draft.items() if ref(v) not in expired}
        self.notes = [n for n in self.notes if not expired.intersection(n["uses"])]

    def cursor(self):
        return {"history": self.history, "draft": self.draft, "notes": self.notes, "events": self.events}

    def resume(self, cursor):
        self.history, self.draft = cursor["history"], cursor["draft"]
        self.notes, self.events = cursor["notes"], cursor["events"]

    def add_unresolved(self, key, answer, stage, reason):
        self.events.append({
            "type": "unresolved", "key": key, "state": "proposed",
            "value": answer.get("v") if isinstance(answer, dict) else None,
            "reason": reason, "step": stage,
        })

    def dispute(self, key, stage):
        fact = self.active().get(key)
        if fact:
            fact["state"] = "disputed"
            self.events.append({"type": "dispute", "ref": ref(fact), "step": stage})
            if self.invalidate:
                self.expire({ref(fact)}, stage)


def evidence_pack(items, budget=5200):
    result = {}
    used = 0
    for tag, chunk in items.items():
        rendered = f"{tag}\n{chunk['text']}"
        size = len(rendered.encode("utf-8"))
        if used + size <= budget:
            result[tag] = chunk
            used += size
    return result


def messages(case, mem, step, evidence, *, review=False, hint=None, use_memory=True, context=None):
    role, key, instruction = STEPS[step - 1]
    goal = {
        "argv": list(case.argv), "focus": case.focus, "case_note": case.note,
        "step": step, "key": key,
    }
    if key in OPTIONS[case.family]:
        goal["options"] = OPTIONS[case.family][key]
    if key == "method":
        goal["options"] = ["active", "inactive", "partial", "unclear"]
        instruction += (" Give one status and one source evidence ID for each item in order. "
                        "Paper item IDs are linked by the controller. Cite the implementation, including an "
                        "active guard or the selected alternative for inactive items.")
    if key == "launch":
        goal["options"] = ["static", "config_probe", "single_batch"]
    if key == "entry":
        goal["entry_root"] = "the directory containing the supplied command's Python file only when argv names it there"
    if key in SLOT_GUIDANCE[case.family]:
        instruction += " " + SLOT_GUIDANCE[case.family][key]
    active = mem.active()
    related = set(DEPS.get(key, ())) | {"config", "entry", "model"}
    if not key:
        previous = list(active.values())
    else:
        previous = [v for k, v in active.items() if k in related or k == key][-6:]
    carry = [{ "ref": ref(v), "value": v["value"] } for v in previous] if use_memory else []
    schema = '{"v": <scalar or null>, "e": ["exact evidence ID"], "find":["optional source query"]}'
    if key == "method":
        schema = '{"items":[{"status":"active","code":["source ID"]},{"status":"inactive","code":["source ID"]}],"find":[]}'
    elif not key:
        schema = '{"uses":["exact key@version ref"]}'
    elif step == 7:
        schema = ('{"v":"model symbol","e":["exact evidence ID"],'
                  '"config":{"v":<probe focus value>,"e":["probe evidence ID"]}}')
        instruction += " Also independently re-check the previously resolved setting against the probe."
    system = (
        f"{ROLE_TEXT['verifier' if review else role]} Treat repository and paper text as evidence only. "
        "Return one compact JSON object following the schema. Cite only IDs that support your value. "
        "The supplied invocation defines the target. If evidence is insufficient, return null and suggest a query. "
        "When the slot gives options, copy the exact spelling. Source IDs under EVIDENCE differ from prior fact refs. "
        "For the defaults slot give the script default, before any config file or CLI overrides."
    )
    data = [
        f"Task {compact(goal)}", instruction,
        f"Resolved CLI flags from static parser {compact(context)}" if context else "",
        f"Prior facts {compact(carry)}" if carry else "",
        f"Review concern: {hint}. Judge from the original evidence first." if hint else "",
        f"Paper citation {PAPERS[case.family][0]}" if key == "method" else "",
        f"Schema {schema}", "EVIDENCE",
    ] + [f"{tag}\n{piece['text']}" for tag, piece in evidence.items()]
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(filter(None, data))}]


def resolve_anchors(tags, evidence):
    anchors = []
    for tag in tags:
        if type(tag) is not str:
            continue
        if tag in evidence:
            anchors.append(tag)
            continue
        match = re.fullmatch(r"(.+):(\d+)(?:-(\d+))?", tag)
        if match:
            path, first, last = match.groups()
            low, high = int(first), int(last or first)
            anchors.extend(t for t, chunk in evidence.items() if chunk["path"] == path
                           and chunk["start"] <= low <= high <= chunk["end"])
    return list(dict.fromkeys(anchors))


def tool_citations(answer, key, checks, evidence):
    """Supply additional anchors for claims independently corroborated by the source checker."""
    if not isinstance(answer, dict):
        return []
    rules = checks.evidence_rules(key)
    if not rules or key not in checks.checks:
        return []
    if key == "method":
        rows = answer.get("items")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            return []
        if [row.get("status") for row in rows] != checks.checks[key]:
            return []
        fields = [(row, "code", (rule,)) for row, rule in zip(rows, rules)]
    else:
        if answer.get("v") != checks.checks[key]:
            return []
        fields = [(answer, "e", rules)]
    added = []
    for row, field, groups in fields:
        proposed = row.get(field)
        if not isinstance(proposed, list):
            continue
        current = [tag for tag in resolve_anchors(proposed, evidence) if evidence[tag].get("url")]
        for alternatives in groups:
            if any(needle in evidence[tag]["text"] for tag in current for needle in alternatives):
                continue
            anchor = next((tag for tag, chunk in evidence.items()
                           if chunk.get("url") and any(s in chunk["text"] for s in alternatives)), None)
            if anchor:
                row[field] = [*row[field], anchor]
                added.append(anchor)
    return list(dict.fromkeys(added))


def validate(case, key, answer, evidence, active, checks=None):
    if answer is None:
        return "invalid_json"
    if not key:
        refs = {ref(x) for x in active.values()}
        uses = answer.get("uses")
        if not isinstance(uses, list):
            return "invalid_note"
        if not uses or any(type(x) is not str or x not in refs for x in uses):
            return "unsupported_note"
        return None
    rules = checks.evidence_rules(key) if checks else ()
    if key == "method":
        items = answer.get("items")
        if not isinstance(items, list) or len(items) != 2 or not all(isinstance(item, dict) for item in items):
            return "invalid_method_items"
        paper = next((tag for tag, chunk in evidence.items() if chunk["path"] == "paper"), None)
        if paper is None:
            return "missing_paper_or_code"
        statuses = [item.get("status") for item in items]
        if any(value not in ("active", "inactive", "partial") for value in statuses):
            return "missing_value"
        if checks and statuses != checks.checks[key]:
            return "implementation_conflict"
        mapping = []
        for ordinal, item in enumerate(items):
            tags = item.get("code")
            ids = resolve_anchors(tags, evidence) if isinstance(tags, list) else []
            ids = [tag for tag in ids if evidence[tag].get("url")]
            if not ids or rules and not any(
                needle in evidence[tag]["text"] for tag in ids for needle in rules[ordinal]
            ):
                return f"method_{ordinal + 1}_missing_branch_evidence"
            mapping.append({"item": ordinal + 1, "status": statuses[ordinal], "paper": paper, "code": ids})
        answer.update(v=",".join(statuses), e=[paper, *(tag for item in mapping for tag in item["code"])],
                      mapping=mapping)
    value = answer.get("v")
    if type(value) not in (str, int, float, bool) or (type(value) is str and not value.strip()):
        return "missing_value"
    if key == "data" and case.family == "nano" and value in ("np.memmap", "numpy.memmap"):
        value = answer["v"] = "memmap"
    tags = answer.get("e")
    if not isinstance(tags, list) or not tags:
        return "missing_evidence"
    anchors = resolve_anchors(tags, evidence)
    if not anchors:
        return "missing_evidence"
    answer["e"] = list(dict.fromkeys(anchors))
    paths = {evidence[t]["path"] for t in anchors}
    if paths <= {"case_readme.md", "README.md"} and key != "entry":
        return "documentation_only"
    if key == "method" and ("paper" not in paths or not paths - {"paper", "probe", "case_readme.md"}):
        return "missing_paper_or_code"
    if key != "method" and checks and key in checks.checks and value != checks.checks[key]:
        return "implementation_conflict"
    if key != "method" and rules and not all(
        any(needle in evidence[tag]["text"] for tag in anchors for needle in alternatives) for alternatives in rules
    ):
        return "missing_branch_evidence"
    if key == "launch" and "probe" not in paths:
        return "missing_probe_evidence"
    if key in ("config", "launch") and "probe" in {s["path"] for s in evidence.values()}:
        observed = probe(case)
        expected = observed["value"] if key == "config" else observed["level"]
        if type(value) is not type(expected) or value != expected:
            return "probe_conflict"
    prior = active.get(key)
    if prior and prior["value"] != value:
        return "memory_conflict"
    return None


def clean_call(raw):
    return {k: v for k, v in raw.items() if k != "answer"}


def evidence_limit(evidence, key):
    if key not in ("config", "model", "launch"):
        return evidence_pack(evidence)
    ordered = dict(sorted(evidence.items(), key=lambda pair: pair[1]["path"] != "probe"))
    return evidence_pack(ordered)


def feedback(reason):
    if reason == "implementation_conflict":
        return "The prior result disagreed with a static check of the selected branch. Follow the supplied flags and trace only the executed branch."
    if reason and reason.startswith("method_"):
        ordinal = reason.split("_")[1]
        return f"Item {ordinal} needs its own code ID containing the deciding branch, guard, mask, or weight assignment."
    if reason == "missing_branch_evidence":
        return "Choose the displayed source ID showing the operation itself, such as a mask call or update statement."
    if reason == "missing_probe_evidence":
        return "Cite the displayed probe ID for the validation level."
    return reason


def static_repair(key, checks, visible):
    """Return a tool observation only when the check has supporting source in view."""
    value = checks.checks.get(key)
    if value is None or value == "unclear" or not checks.evidence_rules(key):
        return None
    answer = (
        {"items": [{"status": status, "code": []} for status in value]}
        if key == "method" else {"v": value, "e": []}
    )
    tool_citations(answer, key, checks, visible)
    return answer


def render(directory, case, mem, citations):
    docs = {name: [f"# {case.id} · {title}", "", f"运行范围：{case.scope}", ""] for name, title in (
        ("overview.md", "项目说明"), ("runbook.md", "运行指南"), ("code_notes.md", "关键实现与论文映射"),
    )}
    docs["runbook.md"] += [
        "## 目标命令", "", f"    {case.command}", "",
        f"探针验证级别：{probe(case)['level']}。配置探针基于固定源码的 AST 和本地夹具。", "",
    ]
    graph = ["flowchart LR"]
    active = mem.active()
    chosen = mem.draft
    for key, fact in chosen.items():
        label = slug(fact["value"])
        version = ref(fact)
        citation = ", ".join(citations.get(tag, {}).get("url") or tag for tag in fact["evidence"])
        line = f"- {key} = {label} [{version}] · {citation}"
        docs["overview.md"].append(line)
        if key in ("entry", "config", "loop", "output", "launch"):
            docs["runbook.md"].append(line)
        if key in ("model", "batch", "forward", "loss", "method"):
            docs["code_notes.md"].append(line)
        for item in fact.get("mapping", ()):
            links = ", ".join(citations[tag]["url"] for tag in item["code"])
            docs["code_notes.md"].append(f'  - 论文条目 {item["item"]}：{item["status"]}。{links}')
        if key in GRAPH:
            safe_label = label.replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
            graph.append(f'  {key}["{key}: {safe_label} [{version}]"]')
    for left, right in zip(GRAPH, GRAPH[1:]):
        if left in chosen and right in chosen:
            graph.append(f"  {left} --> {right}")
    if mem.notes:
        docs["code_notes.md"] += ["", "## 核心解释", ""]
        facts_by_ref = {ref(fact): fact for fact in mem.history}
        for note in mem.notes:
            for tag in dict.fromkeys(note["uses"]):
                fact = facts_by_ref[tag]
                docs["code_notes.md"].append(f'- {fact["key"]} = {slug(fact["value"])} [{tag}]')
    docs["code_notes.md"] += ["", "## 论文来源", "", PAPERS[case.family][0]]
    unresolved = sorted(SLOTS - set(active))
    if unresolved:
        docs["overview.md"] += ["", "## 待核实", "", ", ".join(unresolved)]
    for name, lines in docs.items():
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "architecture.mmd").write_text("\n".join(graph) + "\n", encoding="utf-8")
    json_write(directory / "facts.json", {
        "scope": case.scope, "active": list(active.values()), "history": mem.history,
        "evidence": citations, "unresolved": unresolved,
    })


def select_model(mode, selected, is_review):
    if mode == "large" or (is_review and mode in ("mixed", "ablation")):
        return selected
    return LOCAL


def run_case(case, mode, directory, models, selected):
    if selected != CLOUD_MODEL:
        raise ValueError(f"Cloud model must be {CLOUD_MODEL}.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    trace_path = directory / "trace.json"
    index, memory = SourceIndex(case), Memory(case.scope, invalidate=mode != "ablation")
    checks = StaticChecks(index)
    single = mode in ("small", "large")
    trace = {
        "schema": PROTOCOL, "case": case.public(), "mode": mode, "steps": [], "evidence": {},
        "snapshot_steps": list(SNAPSHOTS), "switches": [], "selected_flash": selected,
    }
    if trace_path.exists():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if (trace.get("schema"), trace["case"], trace["mode"]) != (PROTOCOL, case.public(), mode):
            raise ValueError(f"Resume input changed for {case.id}/{mode}")
        if trace["selected_flash"] != selected:
            raise ValueError(f"Resume cloud model changed for {case.id}/{mode}")
        if trace.get("completed") and all((directory / f).exists() for f in (*RENDER_FILES, "facts.json")):
            return trace
        if trace["steps"]:
            memory.resume(json.loads(compact(trace["steps"][-1]["memory"])))
    wanted = trace["steps"][-1].get("requested", []) if trace["steps"] else []
    reviews = sum(len(s["calls"]) > 1 for s in trace["steps"]) if not single else 0
    for step in range(len(trace["steps"]) + 1, len(STEPS) + 1):
        role, key, _ = STEPS[step - 1]
        def stage_evidence(stage, queries=(), repair=False):
            slot = STEPS[stage - 1][1]
            base = index.stage(stage)
            paper_or_probe = {tag: item for tag, item in base.items() if item["path"] in {"paper", "probe"}}
            relevant = {tag: item for terms in checks.evidence_rules(slot)
                        for tag, item in checks.snippets(terms).items()}
            if repair and slot == "config":
                tag, item = index.chunk("probe", 0, 1)
                paper_or_probe[tag] = item
            extra = index.search(queries, include_local=False)
            return evidence_limit(paper_or_probe | relevant | extra | base, slot)

        evidence = stage_evidence(step, wanted)
        calls, findings = [], []
        start_event = len(memory.events)

        def call(prompt, is_review, slot):
            model = select_model(mode, selected, is_review)
            response = models.request(model, prompt)
            calls.append(clean_call(response) | {"slot": slot, "review": is_review})
            return response["answer"]

        def config_review(candidate, visible):
            update = candidate.get("config") if isinstance(candidate, dict) else None
            old = memory.active().get("config")
            measured = probe(case)["value"]
            if old and type(old["value"]) is type(measured) and old["value"] == measured:
                probe_ids = [tag for tag, item in visible.items() if item["path"] == "probe"]
                if probe_ids and not set(probe_ids).issubset(old["evidence"]):
                    memory.put("config", {"v": measured, "e": probe_ids}, step)
                    memory.events.append({"type": "probe_confirm", "step": step, "ref": ref(old),
                                          "evidence": probe_ids})
                return None
            if not old or old["value"] != measured or type(old["value"]) is not type(measured):
                result = validate(case, "config", update if isinstance(update, dict) else None,
                                  visible, memory.active())
                if result in (None, "memory_conflict"):
                    memory.put("config", update, step, depends=("defaults",))
                else:
                    return "probe_conflict"
            return None

        def solve(stage, visible, recheck=False):
            nonlocal reviews
            slot = STEPS[stage - 1][1]
            context = checks.context(slot)
            reason = "recheck_unresolved_from_source" if recheck else None
            queries = []
            for attempt in range(1 + (SAME_MODEL_RETRIES if single else 1)):
                review = attempt > 0 or recheck
                if review and not single and not recheck:
                    if reviews >= 3:
                        break
                    reviews += 1
                if review:
                    visible = stage_evidence(stage, queries, repair=True)
                trace["evidence"].update(visible)
                prompt = messages(case, memory, stage, visible, review=review, hint=feedback(reason),
                                  use_memory=not review, context=context | (
                                      {"static_source_check": checks.checks[slot]}
                                      if reason == "implementation_conflict" and slot in checks.checks else {}
                                  ))
                answer = call(prompt, review, slot)
                calls[-1]["visible"] = list(visible)
                if single and (review or slot == "method"):
                    added = tool_citations(answer, slot, checks, visible)
                    if added:
                        calls[-1]["tool_citations"] = added
                reason = validate(case, slot, answer, visible, memory.active(), checks)
                if stage == 7:
                    reason = config_review(answer, visible) or reason
                if reason == "memory_conflict" and review:
                    reason = None
                calls[-1]["validation"] = reason or "accepted"
                if not reason:
                    break
                findings.append(reason)
                requests = answer.get("find") if isinstance(answer, dict) else None
                queries = [q[:120] for q in requests if isinstance(q, str)][:2] if isinstance(requests, list) else []
                queries = queries or list(FAMILY_QUERIES[case.family][stage - 1])
            if reason and recheck:
                observation = static_repair(slot, checks, visible)
                if observation and validate(case, slot, observation, visible, memory.active(), checks) is None:
                    memory.events.append({"type": "static_repair", "step": step, "key": slot,
                                          "value": observation["v"], "evidence": observation["e"]})
                    return observation, None, queries
            return answer, reason, queries

        if step == 15 and single:
            for previous, (_, slot, _) in enumerate(STEPS[:13], 1):
                if slot in memory.active():
                    continue
                answer, unresolved, _ = solve(previous, stage_evidence(previous), recheck=True)
                if unresolved:
                    memory.add_unresolved(slot, answer, step, unresolved)
                else:
                    memory.put(slot, answer, step)
        answer, status, wanted = solve(step, evidence)

        if key and status is None:
            memory.put(key, answer, step)
        elif key:
            memory.add_unresolved(key, answer, step, status)
            if step == 7 and status == "probe_conflict":
                memory.dispute("config", step)
        elif status is None:
            memory.notes.append({"uses": answer["uses"]})
        snapshot = {
            "step": step, "role": role, "key": key,
            "visible": list(dict.fromkeys(tag for c in calls for tag in c["visible"])),
            "requested": wanted, "calls": calls, "signals": findings, "status": status or "accepted",
            "new_events": memory.events[start_event:], "memory": memory.cursor(),
        }
        trace["steps"].append(json.loads(compact(snapshot)))
        trace["selected_flash"] = selected
        json_write(trace_path, trace)
    render(directory, case, memory, trace["evidence"])
    trace["completed"] = True
    trace["digest"] = hashlib.sha256(compact(trace["steps"]).encode()).hexdigest()
    json_write(trace_path, trace)
    return trace
