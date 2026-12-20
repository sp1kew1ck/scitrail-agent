import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scitrail.agent import AgentRun, Facts
from scitrail.artifacts import FILES, SECTIONS, validate_artifact
from scitrail.course import check, replay, score
from scitrail.model import CLOUD_MODEL, LOCAL
from scitrail.repository import Repository


def fact(key, value, *, depends=(), evidence=("e1",)):
    return {"scope": "run", "key": key, "value": value,
            "evidence": list(evidence), "depends": list(depends)}


class RecordingModel:
    def __init__(self):
        self.calls = []

    def request(self, model, messages):
        self.calls.append((model, messages))
        return {"answer": {"value": 2, "evidence": ["e1"]}, "model": model, "usage": {}}


class RepositoryTests(unittest.TestCase):
    def test_search_and_file_scope_in_unseen_project(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "experiment"
            root.mkdir()
            (root / "spectrum.py").write_text("class EstimateSpectrum:\n    pass\n", encoding="utf-8")
            (root / "broken.py").write_text("def ReadSamples(:\n    pass\n", encoding="utf-8")
            outside = root.parent / "outside.py"
            outside.write_text("must_not_be_read", encoding="utf-8")
            try:
                (root / "linked.py").symlink_to(outside)
            except OSError:
                pass
            repository = Repository(root)
            self.assertEqual(repository.search("EstimateSpectrum", symbols=True)[0]["path"], "spectrum.py")
            self.assertEqual(repository.search("ReadSamples", symbols=True)[0]["line"], 1)
            for path in ("../outside.py", "linked.py", str(outside)):
                with self.assertRaises(ValueError):
                    repository.read_file(path)

    def test_git_commit_survives_working_tree_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            source = root / "train.py"
            source.write_text("rate = 2\n", encoding="utf-8")
            subprocess.run(["git", "-C", temp, "add", "train.py"], check=True)
            subprocess.run(["git", "-C", temp, "-c", "user.name=Test", "-c", "user.email=test@example.com",
                            "commit", "-qm", "test"], check=True)
            source.write_text("rate = 3\n", encoding="utf-8")
            self.assertIn("rate = 2", Repository(root, "HEAD", git_revision=True).read_file("train.py")["text"])

    def test_reported_source_range_covers_only_returned_lines(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "branch.py").write_text("\n".join(
                f"setting_{n} = {n}  # " + "context " * 18 for n in range(90)
            ), encoding="utf-8")
            result = Repository(root).read_file("branch.py", 20, 80)
            lines = result["text"].splitlines()
            self.assertEqual(lines[0].split(":")[0], "20")
            self.assertEqual(int(lines[-1].split(":")[0]), result["end"])
            self.assertEqual(result["next_line"], result["end"] + 1)
            self.assertLess(result["end"], 80)

    def test_launch_site_navigation_is_syntax_based(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pipeline.py").write_text(
                "def run():\n    options = parser.parse_args()\n    return options\n\n"
                'if __name__ == "__main__":\n    run()\n', encoding="utf-8"
            )
            self.assertEqual(Repository(root).launch_sites("pipeline.py"), [2, 5])


class MemoryTests(unittest.TestCase):
    def test_revision_propagates_and_replays_from_same_events(self):
        memory = Facts([], [])
        parent = memory.accept(fact("config", 1))
        same = memory.accept(fact("config", 1, evidence=["e2"]))
        self.assertEqual(parent["ref"], same["ref"])
        self.assertEqual(same["evidence"], ["e1", "e2"])
        model = memory.accept(fact("model", "Spectral", depends=[same["ref"]]))
        forward = memory.accept(fact("forward", "convolve", depends=[model["ref"]]))
        memory.events.append({"type": "artifact", "refs": [forward["ref"]]})
        memory.accept(fact("config", 2))
        self.assertEqual(set(memory.active()), {"run.config@2"})
        with_invalidation = replay({"events": memory.events}, True)
        without_invalidation = replay({"events": memory.events}, False)
        self.assertEqual(with_invalidation["affected_artifact_versions"], 1)
        self.assertEqual(without_invalidation["affected_artifact_versions"], 0)

    def test_verifier_routes_using_mode_without_showing_prior_conclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "src"
            source.mkdir()
            (source / "main.py").write_text("rate = 2\n", encoding="utf-8")
            repository = Repository(source)
            for mode, expected in (("small", LOCAL), ("large", CLOUD_MODEL), ("mixed", CLOUD_MODEL)):
                model = RecordingModel()
                run = AgentRun(repository, {"cwd": ".", "argv": ["python", "main.py"]},
                               root / mode, mode, model, CLOUD_MODEL)
                with self.assertRaisesRegex(ValueError, "evidence IDs"):
                    run.submit_fact("config", 3, evidence=["missing"])
                tag = run.execute({"tool": "read_file", "args": {"path": "main.py"}})["id"]
                run.submit_fact("config", 9947, evidence=[tag], risk="evidence_conflict")
                run.review()
                self.assertEqual(model.calls[0][0], expected)
                self.assertNotIn("9947", model.calls[0][1][-1]["content"])
                self.assertIn("rate = 2", model.calls[0][1][-1]["content"])
                self.assertEqual(run.facts.current("run", "config")["value"], 2)

    def test_uncertain_method_enters_review_and_bad_key_gets_feedback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "src"
            source.mkdir()
            (source / "methods.py").write_text("if calibrated:\n    convert(observations)\n", encoding="utf-8")
            run = AgentRun(Repository(source), {"cwd": ".", "paper": [{"statement": "Applies calibration."}]},
                           root / "out", "mixed", RecordingModel(), CLOUD_MODEL)
            evidence = run.execute({"tool": "read_file", "args": {"path": "methods.py"}})["id"]
            run.submit_fact("method", None, evidence=[evidence], reason="The source has a guarded method call.")
            self.assertEqual(run.state["pending"][0]["reason"], "insufficient_method_evidence")
            errors = run.actions({"actions": [{"tool": "submit_fact", "args": {"key": "calibrated", "value": True}},
                                              {"tool": "read_file", "args": {"path": "methods.py"}}]})
            run.feedback(errors)
            self.assertIn("Invalid fact key", run.state["feedback"])
            self.assertIn("2:     convert(observations)", run.state["feedback"])
            self.assertEqual(run.state["feedback_ids"], [evidence])

    def test_config_review_notices_state_even_when_already_cited(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "src"
            source.mkdir()
            (source / "forecast.py").write_text("window = 4\n", encoding="utf-8")
            argv = ["python", "forecast.py", "--window", "4", "--continue"]
            metadata = {"source": "supplied recorded state", "level": "metadata", "cwd": ".",
                        "argv": argv, "metadata": {"estimator": {"window": 9}}}
            run = AgentRun(Repository(source), {"cwd": ".", "argv": argv, "focus": "window",
                                               "observations": {"state": metadata}},
                           root / "out", "mixed", RecordingModel(), CLOUD_MODEL)
            tag = run.execute({"tool": "read_observation", "args": {"name": "state"}})["id"]
            source_tag = run.execute({"tool": "read_file", "args": {"path": "forecast.py"}})["id"]
            run.submit_fact("config", 4, evidence=[tag, source_tag])
            run.review_unintegrated_observations()
            self.assertEqual(run.state["pending"][0]["reason"], "config_state_disagreement")

    def test_line_citations_cannot_expand_the_returned_excerpt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "src"
            source.mkdir()
            (source / "forecast.py").write_text("rate = 1\nwindow = 4\nrate = 2\n", encoding="utf-8")
            run = AgentRun(Repository(source), {"cwd": "."}, root / "out", "small", RecordingModel(), CLOUD_MODEL)
            tag = run.execute({"tool": "read_file",
                               "args": {"path": "forecast.py", "start": 1, "end": 2}})["id"]
            resolved, = run.citations([f"{tag}:L2"], {tag})
            proof = run.state["evidence"][resolved]
            self.assertEqual((proof["start"], proof["end"], proof["text"]), (2, 2, "2: window = 4"))
            self.assertEqual(run.citations([resolved], {tag}), [resolved])
            with self.assertRaisesRegex(ValueError, "outside"):
                run.citations([f"{tag}:2-3"], {tag})
            with self.assertRaisesRegex(ValueError, "Retrieve"):
                run.citations([f"{tag}:2"], set())


class ArtifactTests(unittest.TestCase):
    def test_runbook_uses_exact_argv_level_and_active_refs(self):
        argv = ["python", "main.py", "--rate", "2"]
        task = {"cwd": ".", "argv": argv}
        ref = "run.config@1"
        active = {ref: {"evidence": ["e1"]}}
        sections = [{"id": name, "text": "evidence-based statement", "refs": [ref]}
                    for name in SECTIONS["runbook"]]
        command = {"cwd": ".", "argv": argv, "level": "config_observation", "refs": [ref]}
        artifact = {"sections": sections, "commands": [command]}
        evidence = {"e1": {"kind": "observation", "cwd": ".", "argv": argv, "level": "config_observation"}}
        validate_artifact("runbook", artifact, active, task, evidence)
        with self.assertRaisesRegex(ValueError, "active fact"):
            validate_artifact("runbook", artifact, {}, task, evidence)
        with self.assertRaisesRegex(ValueError, "argv"):
            validate_artifact("runbook", artifact, active, {**task, "argv": list(reversed(argv))}, evidence)
        command["level"] = "executed"
        with self.assertRaisesRegex(ValueError, "verification level"):
            validate_artifact("runbook", artifact, active, task, evidence)

    def test_value_evidence_and_unresolved_scored_separately(self):
        index = {"e1": {"path": "main.py", "start": 1, "end": 3, "text": "2: rate = 2"}}
        rubric = {"values": [2], "anchors": [[["main.py", 2, 2, "rate = 2"]]]}
        self.assertEqual(check(fact("config", 2), rubric, index), (True, True))
        self.assertEqual(check(fact("config", 3), rubric, index), (False, True))
        self.assertEqual(check(fact("config", 2, evidence=[]), rubric, index), (True, False))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            artifacts = {kind: {} for kind in FILES}
            for name in FILES.values():
                (directory / name).touch()
            trace = {"mode": "small", "facts": [], "evidence": {}, "artifacts": artifacts, "steps": [],
                     "calls": [], "reviewed": [],
                     "events": [{"type": "unresolved", "fact": {"key": "config", "reason": "checkpoint is missing"}}]}
            criteria = {"facts": {"config": {"unresolved": ["checkpoint"], "ready": 4}}, "critical": ["config"],
                        "document_facts": {}, "graph": {}}
            self.assertTrue(score(trace, criteria, directory)["success"])
            trace["events"].clear()
            self.assertFalse(score(trace, criteria, directory)["success"])


class ProductWorkflowTests(unittest.TestCase):
    def test_agent_discovery_publishes_four_outputs_and_resumes(self):
        class OfflineModel:
            def __init__(self):
                self.calls = 0

            def request(self, model, messages):
                self.calls += 1
                prompt = messages[-1]["content"]
                if prompt.startswith("Draft architecture"):
                    answer = {"nodes": [{"id": "start", "label": "spectra.py"},
                                        {"id": "estimate", "label": "SpectrumEstimator"}],
                              "edges": [{"from": "start", "to": "estimate", "relation": "constructs",
                                         "refs": ["run.entry@1"]}]}
                elif prompt.startswith("Draft "):
                    kind = prompt.split()[1].rstrip(".")
                    answer = {"sections": [{"id": name, "text": "Entry calls SpectrumEstimator.",
                                             "refs": ["run.entry@1"]} for name in SECTIONS[kind]]}
                    if kind == "runbook":
                        answer["commands"] = [{"cwd": ".", "argv": ["python", "spectra.py"], "level": "static",
                                              "refs": ["run.entry@1"]}]
                elif prompt.startswith("Conclude "):
                    answer = {"facts": []}
                elif "e1 spectra.py:1-2" in prompt:
                    answer = {"actions": [{"tool": "submit_fact", "args": {"key": "entry", "value": "spectra.py",
                                                                          "evidence": ["e1"]}}]}
                else:
                    answer = {"actions": [{"tool": "read_file", "args": {"path": "spectra.py"}}]}
                return {"answer": answer, "model": model, "usage": {}}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / "unknown-repo"
            snapshot.mkdir()
            (snapshot / "spectra.py").write_text("class SpectrumEstimator:\n    pass\n", encoding="utf-8")
            output = root / "output"
            repository = Repository(snapshot)
            task = {"cwd": ".", "argv": [], "revision": repository.revision}
            model = OfflineModel()
            result = AgentRun(repository, task, output, "small", model, CLOUD_MODEL).run()
            self.assertTrue(result["completed"])
            self.assertEqual([r["step"] for r in result["steps"]], list(range(1, 16)))
            self.assertTrue(all((output / name).is_file() for name in FILES.values()))
            before = model.calls
            self.assertEqual(AgentRun(repository, task, output, "small", model, CLOUD_MODEL).run(), result)
            self.assertEqual(model.calls, before)
            self.assertIn("spectra.py#L1-L2", (output / "overview.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
