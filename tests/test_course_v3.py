import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scitrail.agent import AgentRun
from scitrail.claims import normalize
from scitrail.course_v3 import check, edge_passes, load, INPUT, RUBRIC
from scitrail.model import CLOUD_MODEL, LOCAL, Ledger, Models, TransportError
from scitrail.repository import Repository


class ContractTests(unittest.TestCase):
    def test_local_and_cloud_transport_contract(self):
        def reply(request, **kwargs):
            payloads.append(json.loads(request.data))
            return io.BytesIO(json.dumps({
                "model": payloads[-1]["model"], "usage": {"prompt_tokens": 8, "completion_tokens": 7},
                "choices": [{"message": {"content": '{"actions":[]}'}, "finish_reason": "stop"}],
            }).encode())

        with tempfile.TemporaryDirectory() as temp:
            ledger = Ledger(Path(temp) / "quota.sqlite3")
            client = Models(ledger, max_output=300)
            payloads = []
            with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}), patch(
                "scitrail.model.urllib.request.urlopen", side_effect=reply
            ):
                for model in (LOCAL, CLOUD_MODEL):
                    result = client.request(model, [{"role": "user", "content": "Return JSON."}])
                    self.assertEqual(result["answer"], {"actions": []})
            local, cloud = payloads
            self.assertEqual(local["response_format"], {"type": "json_object"})
            self.assertNotIn("response_format", cloud)
            self.assertEqual([p["enable_thinking"] for p in payloads], [False, False])
            self.assertEqual([p["max_tokens"] for p in payloads], [300, 300])
            self.assertEqual(ledger.summary()[CLOUD_MODEL]["remaining"], 999_985)

    def test_cloud_transport_rejects_unsupported_requests_and_unverified_responses(self):
        messages = [{"role": "user", "content": "Return JSON."}]
        with tempfile.TemporaryDirectory() as temp:
            ledger = Ledger(Path(temp) / "quota.sqlite3")
            client = Models(ledger)
            usage = {"prompt_tokens": 8, "completion_tokens": 7}
            with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}), patch(
                "scitrail.model.urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps({"model": "unexpected-model", "usage": usage}).encode()),
            ) as send:
                with self.assertRaisesRegex(TransportError, "Unsupported model"):
                    client.request("unexpected-model", messages)
                send.assert_not_called()
                with self.assertRaisesRegex(TransportError, "Cloud response did not confirm"):
                    client.request(CLOUD_MODEL, messages)
                send.assert_called_once()
                self.assertEqual(ledger.summary()[CLOUD_MODEL]["remaining"], 999_985)

    def test_scalar_normalization_uses_declared_type(self):
        self.assertIs(normalize("False", "boolean"), False)
        self.assertEqual(normalize("4", "integer"), 4)
        self.assertEqual(normalize("4", "string"), "4")
        with self.assertRaises(ValueError):
            normalize(True, "integer")

    def test_wrong_line_and_wrong_revision_are_rejected(self):
        rule = {"values": [True], "anchors": [[["driver.py", 10, 10, "evaluate(ema)"]]]}
        fact = {"value": True, "evidence": ["e1"]}
        source = {"kind": "source", "revision": "fixed", "path": "driver.py",
                  "text": "10: evaluate(regular)\n11: evaluate(ema)"}
        self.assertEqual(check(fact, rule, {"e1": source}, "fixed"), (True, False))
        source["text"] = "10: evaluate(ema)"
        self.assertEqual(check(fact, rule, {"e1": source}, "other"), (True, False))
        self.assertEqual(check(fact, rule, {"e1": source}, "fixed"), (True, True))

    def test_graph_rejects_reverse_edge_and_forged_node_role(self):
        facts = {"run.model@1": {"scope": "run", "key": "model"},
                 "run.entry@1": {"scope": "run", "key": "entry"}}
        graph = {"nodes": [{"id": "a", "role": "entry", "ref": "run.entry@1"},
                           {"id": "b", "role": "model", "ref": "run.model@1"}],
                 "edges": [{"from": "a", "to": "b", "relation": "constructs", "refs": ["run.model@1"]}]}
        rule = {"from_roles": ["entry"], "to_roles": ["model"], "relations": ["constructs"], "via": ["model"]}
        self.assertTrue(edge_passes(graph, rule, facts))
        graph["edges"][0].update({"from": "b", "to": "a"})
        self.assertFalse(edge_passes(graph, rule, facts))
        graph["nodes"][0]["role"] = "model"
        self.assertFalse(edge_passes(graph, rule, facts))

    def test_rubric_is_private_and_tasks_keep_all_thirteen_cases(self):
        tasks, rubric = load(INPUT), load(RUBRIC)
        self.assertEqual(len(tasks), 13)
        self.assertEqual({row["id"] for row in tasks}, set(rubric))
        self.assertTrue(all(row["task"].get("claims") for row in tasks))
        for row in tasks:
            self.assertFalse(any("values" in claim or "anchors" in claim for claim in row["task"]["claims"].values()))
            old = row["task"]["observations"].get("repository_note")
            if old:
                self.assertEqual(old["level"], "reference")
        vision = rubric["vision-ema-eval"]["facts"]["method"]["items"][0]["anchors"]
        self.assertNotIn(372, [anchor[1] for group in vision for anchor in group])

    def test_reference_is_not_runtime_proof_and_verifier_uses_read_only_tools(self):
        class Model:
            def __init__(self):
                self.calls = []

            def request(self, model, messages):
                prompt = messages[-1]["content"]
                self.calls.append((model, prompt))
                if len(self.calls) == 1:
                    answer = {"actions": [{"tool": "read_file", "args": {"path": "driver.py"}},
                                          {"tool": "submit_fact", "args": {"key": "config", "value": 999}}]}
                else:
                    answer = {"value": "3", "evidence": ["e2"], "reason": "Observed assignment.",
                              "proof": {"selection": ["e2"], "effect": ["e2"]}}
                return {"answer": answer, "model": model, "usage": {}}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "driver.py").write_text("rate = 3\n", encoding="utf-8")
            task = {"cwd": ".", "focus": "rate", "focus_type": "integer",
                    "observations": {"note": {"source": "historical note", "text": "An older release used 99.",
                                              "level": "reference"}}}
            model = Model()
            trace = AgentRun(Repository(root), task, root / "out", "mixed", model, CLOUD_MODEL)
            evidence = trace.execute({"tool": "read_observation", "args": {"name": "note"}})["id"]
            result = trace.submit_fact("config", "99", evidence=[evidence])
            self.assertEqual(result["status"], "disputed")
            self.assertIsNone(trace.facts.current("run", "config"))
            trace.review()
            self.assertEqual([called for called, _ in model.calls], [LOCAL, LOCAL])
            self.assertEqual(trace.state["reviewed"][0]["review_kind"], "evidence_repair")
            self.assertIn("rate = 3", model.calls[1][1])
            self.assertEqual(trace.facts.current("run", "config")["value"], 3)
            self.assertEqual(trace.state["reviewed"][0]["call"], 1)

    def test_replacement_needs_separate_selection_and_effect(self):
        class Model:
            def __init__(self, proof):
                self.proof = proof

            def request(self, model, messages):
                answer = {"value": 3, "evidence": ["e1"],
                          "reason": "The command enables the second branch."}
                if self.proof:
                    answer["proof"] = {"selection": ["e1:2"], "effect": ["e1:3"]}
                return {"answer": answer, "model": model, "usage": {}}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "main.py").write_text("rate = 5\nif opts.fast:\n    rate = 3\n", encoding="utf-8")
            task = {"cwd": ".", "argv": ["python", "main.py", "--fast"], "focus": "rate", "focus_type": "integer"}
            repo = Repository(root)
            for proof in (False, True):
                run = AgentRun(repo, task, root / str(proof), "mixed", Model(proof), CLOUD_MODEL)
                tag = run.execute({"tool": "read_file", "args": {"path": "main.py"}})["id"]
                run.submit_fact("config", 5, evidence=[tag])
                run.submit_fact("config", 3, evidence=[tag])
                run.review()
                self.assertEqual(run.facts.current("run", "config")["value"], 3 if proof else 5)

    def test_evidence_repairs_do_not_consume_independent_budget(self):
        class Model:
            def __init__(self):
                self.models = []

            def request(self, model, messages):
                self.models.append(model)
                return {"answer": {"value": True, "evidence": ["e1"]}, "model": model, "usage": {}}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "driver.py").write_text("flag = True\n", encoding="utf-8")
            names = ("first", "second", "third", "branch")
            task = {"cwd": ".", "claims": {key: {"type": "boolean", "step": 10, "question": key} for key in names}}
            model = Model()
            run = AgentRun(Repository(root), task, root / "out", "mixed", model, CLOUD_MODEL)
            tag = run.execute({"tool": "read_file", "args": {"path": "driver.py"}})["id"]
            for key in names:
                run.queue({"scope": "run", "key": key, "value": True, "evidence": [tag], "depends": []},
                          "branch_ambiguity" if key == "branch" else "missing_runtime_support")
            run.review()
            self.assertEqual(model.models, [CLOUD_MODEL, LOCAL, LOCAL, LOCAL])
            self.assertEqual(run.facts.current("run", "branch")["value"], True)

    def test_omitted_key_can_escalate_after_local_repair(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "main.py").write_text("mode = 'fast'\n", encoding="utf-8")
            run = AgentRun(Repository(root), {"cwd": ".", "focus": "mode"}, root / "out", "mixed", None, CLOUD_MODEL)
            tag = run.execute({"tool": "read_file", "args": {"path": "main.py"}})["id"]
            run.state["reviewed"].append({"reason": "missing_runtime_support",
                                          "fact": {"scope": "run", "key": "config"}})
            run.queue_missing_claims()
            self.assertEqual(run.state["pending"][0]["fact"]["evidence"], [tag])
            self.assertEqual(run.state["pending"][0]["reason"], "unresolved_execution_branch")


if __name__ == "__main__":
    unittest.main()
