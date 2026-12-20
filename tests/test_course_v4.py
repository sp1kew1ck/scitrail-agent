import unittest
from pathlib import Path

from scitrail.course import load
from scitrail.course_v3 import INPUT, RUBRIC
from scitrail.repository import Repository
from scripts.prepare_course_v4_rubric import OUTPUT
from scripts.score_course_v4 import authentic_source, grade_behavior


class PrimaryProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {row["id"]: row for row in load(INPUT)}
        cls.gold = load(RUBRIC)
        cls.primary = load(OUTPUT)

    def score(self, case, behavior, submissions, locations):
        spec = self.tasks[case]
        revision = spec["task"]["revision"]
        repo = Repository(INPUT.parent / spec["root"], revision)
        evidence = {ident: repo.read_file(path, first, last)
                    for ident, (path, first, last) in locations.items()}
        facts = {("run", key): row for key, row in submissions.items()}
        return grade_behavior(facts, self.gold[case], self.primary[case]["primary"][behavior],
                              authentic_source(evidence, repo), revision)["status"]

    def test_ema_requires_selected_branch_even_if_value_matches(self):
        path = "references/classification/train.py"
        answer = {"evaluates_ema": {"value": True, "evidence": ["e1"]}}
        self.assertEqual(self.score("vision-ema-eval", "ema", answer, {"e1": (path, 353, 358)}), "supported")
        self.assertEqual(self.score("vision-ema-eval", "ema", answer, {"e1": (path, 368, 374)}),
                         "insufficient_evidence")

    def test_equivalent_method_mapping_does_not_hide_explicit_conflict(self):
        path = "references/classification/train.py"
        method = {"method": {"value": ["active", "inactive"], "mapping": [["e1"], []]}}
        self.assertEqual(self.score("vision-ema-eval", "ema", method, {"e1": (path, 353, 358)}), "supported")
        method["evaluates_ema"] = {"value": False, "evidence": ["e1"]}
        self.assertEqual(self.score("vision-ema-eval", "ema", method, {"e1": (path, 353, 358)}),
                         "conflicting_or_wrong_value")

    def test_resume_requires_checkpoint_guard_and_overwrite(self):
        accepted = self.gold["nano-resume"]["facts"]["config"]["values"][0]
        answer = {"config": {"value": accepted, "evidence": ["e1"]}}
        scope = {"e1": ("train.py", 158, 167)}
        self.assertEqual(self.score("nano-resume", "effective_layers", answer, scope), "supported")
        self.assertEqual(self.score("nano-resume", "effective_layers", answer, {"e1": ("train.py", 167, 167)}),
                         "insufficient_evidence")
        answer["config"]["value"] = 2
        self.assertEqual(self.score("nano-resume", "effective_layers", answer, scope),
                         "conflicting_or_wrong_value")

    def test_unregistered_text_or_wrong_revision_does_not_count(self):
        case = self.tasks["nano-resume"]
        repo = Repository(INPUT.parent / case["root"], case["task"]["revision"])
        good = repo.read_file("configurator.py", 45, 45)
        forged = {**good, "text": "45: globals()[key] = attempt  # invented"}
        documents = {"good": good, "fabricated": forged, "other_version": {**good, "revision": "other"},
                     "historical_note": {**good, "kind": "reference"}}
        self.assertEqual(set(authentic_source(documents, repo)), {"good"})

    def test_all_thirteen_tasks_have_one_to_three_primary_behaviors(self):
        self.assertEqual(set(self.tasks), set(self.primary))
        self.assertEqual(set(self.tasks), set(self.gold))
        self.assertEqual(len(self.primary), 13)
        for case in self.primary.values():
            self.assertIn(len(case["primary"]), (1, 2, 3))
            self.assertTrue(all(item["proofs"] for item in case["primary"].values()))


if __name__ == "__main__":
    unittest.main()
