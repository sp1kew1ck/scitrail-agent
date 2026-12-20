import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scitrail.agent import AgentRun
from scitrail.artifacts import validate_artifact
from scitrail.audit import AuditedRun, PENDING, units, verdicts
from scitrail.local import BUDGET, LocalModel, StopRun
from scitrail.model import CLOUD_MODEL
from scitrail.repository import Repository


class TopicSixTests(unittest.TestCase):
    def make_run(self, directory):
        path = Path(directory)
        (path / "train.py").write_text("model = Model()\nmodel.forward()\n")
        repo = Repository(path)
        task = {"revision": repo.revision, "argv": ["python", "train.py"], "cwd": "."}
        run = AuditedRun(repo, task, path / "out", "small", None, CLOUD_MODEL)
        evidence = run.execute({"tool": "read_file", "args": {"path": "train.py"}})["id"]
        for key, value in (("entry", "train.py"), ("model", "Model")):
            run.facts.accept({"scope": "run", "key": key, "value": value, "depends": [], "evidence": [evidence]})
        return run

    def test_repair_keeps_supported_sections_and_marks_unresolved(self):
        with TemporaryDirectory() as path:
            run = self.make_run(path)
            sections = [{"id": key, "text": text, "refs": ["run.entry@1"]} for key, text in (
                ("purpose", "Trace a Python entry."), ("structure", "A CUDA trainer is started."), ("experiment", "Uses train.py."))]
            run.submit_artifact("overview", sections=sections)
            corrections = [
                {"verdicts": [{"id": key, "status": status, "reason": "source"} for key, status in (
                    ("purpose", "supported"), ("structure", "contradicted"), ("experiment", "supported"))]},
                {},
            ]
            with patch.object(run, "call", side_effect=corrections):
                run.audit_documents()
            actual = run.state["artifacts"]["overview"]["sections"]
            self.assertEqual([item["text"] for item in actual], ["Trace a Python entry.", PENDING, "Uses train.py."])
            self.assertEqual(run.state["document_audit"]["overview"]["unresolved"], ["structure"])

    def test_unsupported_edge_is_removed_after_targeted_retrieval(self):
        with TemporaryDirectory() as path:
            run = self.make_run(path)
            edges = [{"from": a, "to": b, "relation": "constructs", "refs": ["run.model@1"]}
                     for a, b in (("entry", "model"), ("model", "entry"))]
            nodes = [{"id": key, "role": key, "ref": f"run.{key}@1", "label": key}
                     for key in ("entry", "model")]
            run.submit_artifact("architecture", edges=edges, nodes=nodes)
            responses = [
                {"verdicts": [
                    {"id": "edge-0", "status": "supported", "reason": "line 1"},
                    {"id": "edge-1", "status": "contradicted", "reason": "direction", "query": "Model"}]},
                {},
            ]
            with patch.object(run, "call", side_effect=responses):
                run.audit_documents()
            artifact = run.state["artifacts"]["architecture"]
            self.assertEqual(len(artifact["edges"]), 1)
            self.assertEqual(units("architecture", artifact, run.facts.active())["edge-0"]["text"][:3],
                             ["train.py", "constructs", "Model"])
            self.assertTrue(any(event["type"] == "document_retrieval" and event["queries"]
                                for event in run.state["events"]))

    def test_invalid_and_duplicate_verdicts_remain_unresolved(self):
        rows = [{"id": "edge-0", "status": "supported", "reason": "line 1"}] * 2
        rows.append({"id": "edge-1", "status": [], "reason": "malformed model JSON"})
        result = verdicts({"verdicts": rows}, {"edge-0": {}, "edge-1": {}})
        self.assertEqual({item["status"] for item in result.values()}, {"insufficient"})

    def test_runbook_cannot_overstate_execution(self):
        with TemporaryDirectory() as path:
            run = self.make_run(path)
            artifact = {"sections": [{"id": key, "text": "Run the entry.", "refs": ["run.entry@1"]}
                                     for key in ("setup", "configuration", "outputs")],
                        "commands": [{"argv": run.task["argv"], "cwd": ".", "level": "executed",
                                      "refs": ["run.entry@1"]}]}
            with self.assertRaisesRegex(ValueError, "requires an observation"):
                validate_artifact("runbook", artifact, run.facts.active(), run.state["case"], run.state["evidence"])

    def test_failed_call_counts_against_budget(self):
        with TemporaryDirectory() as path:
            ledger = Path(path) / "requests.json"
            client = LocalModel("http://localhost", ledger, {**BUDGET, "requests": 1})
            with patch("scitrail.local.urllib.request.urlopen", side_effect=TimeoutError):
                with self.assertRaisesRegex(StopRun, "budget"):
                    client.complete([])
            attempts = json.loads(ledger.read_text(encoding="utf-8"))
            self.assertEqual([attempt["status"] for attempt in attempts], ["transport_error"])
