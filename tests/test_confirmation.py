import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scitrail.agent import AgentRun, Facts, reviewer_response
from scitrail.artifacts import publish
from scitrail.model import CLOUD_MODEL, LOCAL
from scitrail.repository import Repository, digest
from scripts.analyze_confirmation import controls, measure_memory, replay
from scripts.confirm_course import SharedPrefix


class ConfirmationTests(unittest.TestCase):
    def test_late_dependencies_reach_publication_and_corrected_graph_can_be_restored(self):
        seed = Facts([], [])

        def write(store, key, value, depends=(), scope="run"):
            return store.accept({"scope": scope, "key": key, "value": value,
                                 "depends": list(depends), "evidence": ["e1"]})["ref"]

        def graph(ref):
            return {"nodes": [{"id": "start", "label": "Launcher"},
                              {"id": "result", "role": "output", "label": "Output", "ref": ref}],
                    "edges": [{"from": "start", "to": "result", "relation": "writes", "refs": [ref]}]}

        source = write(seed, "config", 1)
        result = write(seed, "output", "old")
        other = write(seed, "config", 1, scope="reference")
        model = write(seed, "model", "Original", [source])
        self.assertEqual(write(seed, "output", "old", [model]), result)
        seed.events.append({"type": "artifact", "kind": "architecture", "refs": [result]})

        for invalidate in (True, False):
            with self.subTest(invalidate=invalidate), TemporaryDirectory() as path:
                store = Facts([], [], invalidate)
                for event in seed.events:
                    if event["type"] == "accept":
                        store.accept(event["fact"])
                    else:
                        store.events.append(event)
                replacement = write(store, "config", 2)
                self.assertIn(other, store.active())
                self.assertEqual(result in store.active(), not invalidate)
                target = Path(path) / "architecture.mmd"
                publish(Path(path), {}, {"architecture": graph(result)}, store.active(), {"e1": {}})
                self.assertEqual(target.exists(), not invalidate)
                observed = replay(store.events, invalidate)
                self.assertEqual(observed["stale_documents"], ["architecture"])
                self.assertEqual(bool(observed["published_documents_with_stale_dependencies"]), not invalidate)
                revised_model = write(store, "model", "Replacement", [replacement])
                revised_result = write(store, "output", "new", [revised_model])
                publish(Path(path), {}, {"architecture": graph(revised_result)}, store.active(), {"e1": {}})
                self.assertIn("output: new", target.read_text(encoding="utf-8"))

    def test_prefix_disallows_divergence_before_revision(self):
        messages = [{"role": "user", "content": "a"}]
        old = {"model": "test", "request_digest": digest(["test", messages]), "content": '{"value":2}'}
        cache = SharedPrefix(None, {"calls": [old], "events": []}, [])
        self.assertEqual(cache.request("test", messages)["answer"], {"value": 2})
        with self.assertRaisesRegex(ValueError, "before any recursive"):
            cache.request("test", messages)

    def test_revised_configuration_triggers_local_recovery_with_new_versions(self):
        class ReplySequence:
            def __init__(self):
                self.models = []
                self.values = iter((2, "Replacement", "new checkpoint"))

            def request(self, model, messages):
                self.models.append(model)
                answer = {"value": next(self.values), "evidence": ["e1"], "reason": "The CLI selects the second branch.",
                          "proof": {"selection": ["e1:1"], "effect": ["e1:2-4"]}}
                return {"answer": answer, "model": model, "content": None, "usage": {}}

        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "start.py").write_text("if args.fast:\n    depth = 2\n    model = Replacement()\n    output = 'new checkpoint'\n",
                                          encoding="utf-8")
            model = ReplySequence()
            run = AgentRun(Repository(root), {"cwd": ".", "argv": ["python", "start.py", "--fast"],
                                             "focus": "depth", "focus_type": "integer"},
                           root / "run", "mixed", model, CLOUD_MODEL)
            ref = run.execute({"tool": "read_file", "args": {"path": "start.py"}})["id"]
            config = run.submit_fact("config", 1, evidence=[ref])["ref"]
            implementation = run.submit_fact("model", "Original", evidence=[ref])["ref"]
            result = run.submit_fact("output", "old checkpoint", evidence=[ref])["ref"]
            run.submit_fact("config", 2, evidence=[ref])
            run.review()
            self.assertEqual(model.models, [CLOUD_MODEL, LOCAL, LOCAL])
            self.assertFalse({config, implementation, result} & run.facts.active().keys())
            config_new = run.facts.current("run", "config")
            model_new = run.facts.current("run", "model")
            result_new = run.facts.current("run", "output")
            self.assertEqual((config_new["value"], model_new["value"], result_new["value"]),
                             (2, "Replacement", "new checkpoint"))
            self.assertEqual((model_new["depends"], result_new["depends"]),
                             ([config_new["ref"]], [model_new["ref"]]))

    def test_verifier_accepts_wrapped_tool_actions_and_single_value(self):
        action = {"tool": "read_file", "args": {"path": "main.py"}}
        self.assertEqual(reviewer_response([{"actions": [action]}]), {"actions": [action]})
        self.assertEqual(reviewer_response([{"value": True}]), {"value": True})
    def test_replay_distinguishes_flagged_drafts_from_published_stale_output(self):
        trials = controls()
        self.assertEqual(len(trials), 8)
        for trial in trials:
            with self.subTest(trial=trial["name"], revision=trial["revision"]):
                on, off = (trial["outcomes"][flag] for flag in ("True", "False"))
                self.assertEqual(on["revision_opportunities"], int(trial["revision"]))
                self.assertEqual(off["revision_opportunities"], int(trial["revision"]))
                self.assertEqual(on["published_documents_with_stale_dependencies"], [])
                self.assertEqual(len(off["published_documents_with_stale_dependencies"]), int(trial["revision"]))

    def test_stage_correctness_and_retention_count_only_ready_facts(self):
        def field(key, value):
            return {"scope": "run", "key": key, "state": "verified", "value": value}

        rubric = {"facts": {"first": {"ready": 4, "values": [5]}, "later": {"ready": 9, "values": [7]}}}
        trace = {"steps": [{"step": 4, "active": [field("first", 5), field("later", 6)]},
                           {"step": 9, "active": [field("first", 5)]},
                           {"step": 13, "active": [field("first", 6), field("later", 7)]}]}
        result = measure_memory(trace, rubric)
        self.assertEqual(result["by_stage"], {4: 1.0, 9: 2 / 3, 13: 0.5})
        self.assertEqual(result["retention"], [{"opportunities": 1, "retained": 1},
                                              {"opportunities": 1, "retained": 0}])


if __name__ == "__main__":
    unittest.main()
