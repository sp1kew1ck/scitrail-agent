"""Check document claims against source and repair localized failures."""
import json
from copy import deepcopy

from .agent import AgentRun
from .local import StopRun

STATUSES = {"supported", "contradicted", "insufficient"}
PRIORITY = ("runbook", "code_notes", "architecture", "overview")
PENDING = "待核实。现有证据不足以发布原结论。"


def units(kind, artifact, active):
    if kind == "architecture":
        nodes = {node["id"]: node for node in artifact["nodes"]}
        def label(key):
            node = nodes[key]
            return active.get(node.get("ref"), {}).get("value", node["label"])
        return {
            f"edge-{i}": {"text": [label(edge["from"]), edge["relation"], label(edge["to"]), edge.get("condition", "")],
                          "refs": edge["refs"]}
            for i, edge in enumerate(artifact["edges"])
        }
    return {section["id"]: {"text": section["text"], "refs": section["refs"]}
            for section in artifact["sections"]}


def verdicts(answer, expected):
    result = {key: {"status": "insufficient", "reason": "Audit returned no valid verdict."} for key in expected}
    if not isinstance(answer, dict) or not isinstance(answer.get("verdicts"), list):
        return result
    seen = set()
    for row in answer["verdicts"]:
        if not isinstance(row, dict):
            continue
        key, status, reason = row.get("id"), row.get("status"), row.get("reason")
        if not isinstance(key, str) or key not in result:
            continue
        if key in seen:
            result[key] = {"status": "insufficient", "reason": "Duplicate verdict."}
        elif isinstance(status, str) and status in STATUSES and isinstance(reason, str) and reason.strip():
            query = row.get("query")
            result[key] = {"status": status, "reason": reason.strip()[:200],
                           "query": query[:120] if isinstance(query, str) else ""}
        seen.add(key)
    return result


class AuditedRun(AgentRun):
    def packet(self, kind, artifact, subset=None):
        active = self.facts.active()
        candidates = units(kind, artifact, active)
        if subset is not None:
            candidates = {key: candidates[key] for key in subset if key in candidates}
        index = self.state["evidence"]
        packet, snippets = {}, {}
        for key, unit in candidates.items():
            rows = [active[ref] for ref in unit["refs"] if ref in active]
            # Include exact observation metadata and source text. Fact values help locate the
            # distinction under review, and the prompt requires primary evidence for a verdict.
            tags = list(dict.fromkeys(tag for row in rows for tag in row["evidence"] if tag in index))
            tags = [tag for tag in tags if index[tag]["kind"] in {"source", "observation"}][:10]
            for tag in tags:
                snippets.setdefault(tag, self.excerpt(tag)[:1650])
            packet[key] = {**unit, "evidence_ids": tags,
                           "facts": {row["ref"]: row["value"] for row in rows}}
        return packet, snippets

    def check_document_evidence(self, kind, artifact, subset=None):
        packet, snippets = self.packet(kind, artifact, subset)
        if not packet:
            return {}
        answer = self.call(
            "document_audit",
            'Review each section or directed graph edge against the cited source excerpts and exact argv/cwd. '
            'Fact values are leads, and the source must support the substantive claims or the relation in that '
            'direction. Treat execution as observed only for applicable observations. Mark contradictions '
            'contradicted, missing support insufficient, and otherwise supported. Do not penalize explicit '
            'uncertainty. Return {"verdicts":[{"id":"...","status":"supported|contradicted|insufficient",'
            '"reason":"short concrete reason","query":"source symbol to search if needed"}]} for every supplied id.',
            self.task_context(paper=kind == "code_notes") + "\n" + json.dumps(
                {"units": packet, "sources": snippets}, ensure_ascii=False),
            visible=list(snippets),
        )
        checks = verdicts(answer, packet)
        self.state["events"].append({"type": "document_verdicts", "artifact": kind, "units": packet,
                                     "verdicts": checks, "request": len(self.state["calls"])})
        return checks

    def repair_document(self, kind, artifact, issues):
        packet, snippets = self.packet(kind, artifact, issues)
        feedback = []
        queries = list(dict.fromkeys(item.get("query") or "" for item in issues.values()))
        for query in [query for query in queries if query][:3]:
            hits = self.repo.search(query)[:2]
            feedback.append({"query": query, "hits": hits})
            for hit in hits:
                evidence = self.execute({"tool": "read_file", "args": {
                    "path": hit["path"], "start": max(1, hit["line"] - 5), "end": hit["line"] + 6}})
                snippets[evidence["id"]] = self.excerpt(evidence["id"])
        self.state["events"].append({"type": "document_retrieval", "artifact": kind, "queries": feedback,
                                     "visible": list(snippets)})
        answer = self.call(
            "document_repair",
            'Repair only the listed units. Keep the output concise. Use the retrieved code and cite active '
            'fact refs. If a new source proves an existing fact wrong or adds support, optionally propose an '
            'updated fact with {"key":"...","value":true,"evidence":["e9"],"reason":"..."}. '
            'For a section use id,text,refs. For an edge use id,from,to,relation,refs and optional condition. '
            'Omit a replacement if evidence is still insufficient. Return {"replacements":[...],"facts":[...]}.',
            self.context(paper=kind == "code_notes") + "\n" + json.dumps(
                {"units": packet, "issues": issues, "sources": snippets, "nodes": artifact.get("nodes", [])},
                ensure_ascii=False),
            visible=list(snippets),
        )
        if not isinstance(answer, dict):
            return artifact, {}
        pending = len(self.state["pending"])
        facts = answer.get("facts")
        if isinstance(facts, list):
            for candidate in facts[:2]:
                if not isinstance(candidate, dict) or candidate.get("key") not in {
                    ref.split(".")[1].split("@")[0] for item in packet.values() for ref in item["refs"]
                }:
                    continue
                try:
                    self.submit_fact(**candidate)
                except (TypeError, ValueError, KeyError, AttributeError) as error:
                    self.state["events"].append({"type": "document_repair_rejected", "reason": str(error)})
        if len(self.state["pending"]) > pending:
            self.review()
        active = self.facts.active()
        by_key = {row["key"]: ref for ref, row in active.items() if row["scope"] == "run"}
        replacements = answer.get("replacements")
        if not isinstance(replacements, list):
            return artifact, {}
        patched = deepcopy(artifact)
        changes = {}
        field = "edges" if kind == "architecture" else "sections"
        for change in replacements:
            if not isinstance(change, dict) or not isinstance(change.get("id"), str) or change["id"] not in issues:
                continue
            key = change["id"]
            refs = change.get("refs")
            if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
                continue
            refs = [by_key.get(ref, ref) for ref in refs]
            if any(ref not in active for ref in refs):
                continue
            if field == "edges":
                index = int(key.removeprefix("edge-"))
                nodes = {node["id"] for node in patched["nodes"]}
                if any(change.get(end) not in nodes for end in ("from", "to")
                       if isinstance(change.get(end), str)) or not all(
                           isinstance(change.get(end), str) for end in ("from", "to", "relation")):
                    continue
                item = {name: change[name] for name in ("from", "to", "relation")}
                if isinstance(change.get("condition"), str):
                    item["condition"] = change["condition"]
            else:
                index = next(i for i, section in enumerate(patched[field]) if section["id"] == key)
                if not isinstance(change.get("text"), str) or not change["text"].strip():
                    continue
                item = {**patched[field][index], "text": change["text"]}
            patched[field][index] = {**item, "refs": refs}
            changes[key] = patched[field][index]
        return patched, changes

    def audit_documents(self):
        artifacts = self.state["artifacts"]
        audit = self.state.setdefault("document_audit", {})
        before = len(self.state["calls"])
        stopped = None
        for kind in PRIORITY:
            if kind not in artifacts or kind in self.check_artifacts():
                continue
            original = deepcopy(artifacts[kind])
            checks = {key: {"status": "insufficient", "reason": "Audit was not completed."}
                      for key in units(kind, original, self.facts.active())}
            patched, changes, rechecked = original, {}, {}
            try:
                if stopped is None:
                    checks = self.check_document_evidence(kind, original)
                    issues = {key: value for key, value in checks.items() if value["status"] != "supported"}
                    if issues:
                        patched, changes = self.repair_document(kind, original, issues)
                        rechecked = self.check_document_evidence(kind, patched, changes)
            except StopRun as stop:
                stopped = stop
            unresolved = {key for key, item in checks.items()
                          if item["status"] != "supported"
                          and rechecked.get(key, {}).get("status") != "supported"}
            if kind == "architecture":
                patched["edges"] = [edge for index, edge in enumerate(patched["edges"])
                                    if f"edge-{index}" not in unresolved]
                for node in patched["nodes"]:
                    if node.get("ref") not in self.facts.active():
                        node.pop("ref", None)
                if not patched["edges"]:
                    artifacts.pop(kind, None)
                else:
                    artifacts[kind] = patched
            else:
                for section in patched["sections"]:
                    if section["id"] in unresolved:
                        section["text"] = PENDING
                    section["refs"] = [ref for ref in section["refs"] if ref in self.facts.active()]
                artifacts[kind] = patched
            audit[kind] = {"before": checks, "changes": changes, "rechecked": rechecked,
                           "unresolved": sorted(unresolved)}
            self.save()
        self.state["audit_model_calls"] = len(self.state["calls"]) - before
        if stopped is not None:
            raise stopped
