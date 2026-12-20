import tempfile
import unittest
from pathlib import Path

from scitrail.bench import FAMILY_QUERIES, STEPS, Case, SourceIndex, load_cases, probe
from scitrail.engine import Memory, json_write, render, static_repair, tool_citations, validate
from scitrail.model import CLOUD_MODEL, Ledger, QuotaExhausted
from scitrail.score import equal, evidence_check, expected, load_gold, score_case
from scitrail.static import StaticChecks


TRANSFORMER_FIXTURE = Case(
    id="transformer-test", family="wlm", category="override", focus="model",
    argv=("main.py", "--model", "Transformer"),
)


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.case = load_cases("dev")[0]
        self.gold = load_gold()
        self.values = expected(self.case, self.gold)
        self.index = SourceIndex(self.case)

    def write_run(self, directory, wrong=None, stale=False):
        memory = Memory(self.case.scope, not stale)
        citations = {}
        steps = []
        for step, (role, slot, _) in enumerate(STEPS, start=1):
            evidence = self.index.stage(step) | self.index.search(
                list(FAMILY_QUERIES["nano"][step - 1]) + (["probe"] if slot == "config" else [])
            )
            citations.update(evidence)
            if slot:
                tags = list(evidence)
                value = wrong if slot == "config" and wrong is not None else self.values[slot]
                memory.put(slot, {"v": value, "e": tags}, step)
                if slot == "config" and stale:
                    memory.put(slot, {"v": 2, "e": tags}, step)
            steps.append({"step": step, "memory": memory.cursor(), "calls": [], "signals": []})
        render(directory, self.case, memory, citations)
        json_write(directory / "trace.json", {
            "mode": "mixed", "steps": steps, "evidence": citations, "completed": True, "switches": [],
        })

    def test_development_gold_and_stale_diagram(self):
        self.assertEqual(probe(self.case)["block_count"], 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.write_run(path)
            self.assertTrue(score_case(path, self.case, self.gold)["success"])
            self.write_run(path, wrong=6)
            wrong = score_case(path, self.case, self.gold)
            self.assertFalse(wrong["success"])
            self.assertFalse(wrong["facts"]["config"])
            self.write_run(path, wrong=6, stale=True)
            stale = score_case(path, self.case, self.gold)
            self.assertFalse(stale["success"])
            self.assertTrue(stale["facts"]["config"])
            self.assertIn("config@1", stale["stale"]["architecture.mmd"])
            self.write_run(path)
            graph = path / "architecture.mmd"
            graph.write_text(graph.read_text(encoding="utf-8").replace("config: 2", "config: 12"), encoding="utf-8")
            self.assertFalse(score_case(path, self.case, self.gold)["success"])

    def test_dependent_revision(self):
        mem = Memory(self.case.scope)
        mem.put("config", {"v": 6, "e": ["source"]}, 3)
        mem.put("model", {"v": "GPT", "e": ["source"]}, 7)
        mem.put("forward", {"v": "causal_attention", "e": ["source"]}, 8)
        mem.put("config", {"v": 2, "e": ["probe"]}, 13)
        self.assertEqual(set(mem.active()), {"config"})
        self.assertEqual(set(mem.draft), {"config"})

    def test_confirming_same_value_adds_probe_provenance_without_version_churn(self):
        memory = Memory(self.case.scope)
        first = memory.put("config", {"v": 2, "e": ["source"]}, 3)
        confirmed = memory.put("config", {"v": 2, "e": ["probe"]}, 7)
        self.assertEqual(confirmed["version"], first["version"])
        self.assertEqual(memory.draft["config"]["evidence"], ["source", "probe"])
        self.assertEqual([event["type"] for event in memory.events], ["confirm"])

    def test_quota_releases_usage_and_stops_when_unavailable(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "ledger.sqlite3", 100)
            self.assertEqual(ledger.choose(100), CLOUD_MODEL)
            hold = ledger.reserve(CLOUD_MODEL, 90)
            with self.assertRaises(QuotaExhausted):
                ledger.choose(20)
            ledger.close(hold, 6, "settled")
            self.assertEqual(ledger.choose(90), CLOUD_MODEL)
            ledger.exhaust(CLOUD_MODEL)
            with self.assertRaises(QuotaExhausted):
                ledger.choose(1)

    def test_adapter_fixtures_have_explicit_config_gold(self):
        cases = load_cases("adapter_fixtures")
        self.assertEqual(len(cases), 10)
        for c in cases:
            with self.subTest(case=c.id):
                self.assertEqual(probe(c)["value"], self.gold[c.id]["config"])

    def test_qualified_symbol_spellings(self):
        self.assertTrue(equal("np.memmap", "memmap"))
        self.assertTrue(equal("F.cross_entropy", "cross_entropy"))
        self.assertFalse(equal("get_batch", "memmap"))

    def test_pyg_shape_and_requested_symbol_are_retrievable(self):
        case = next(c for c in load_cases("adapter_fixtures") if c.id == "pyg-override")
        index = SourceIndex(case)
        self.assertTrue(any("Shapes:" in item["text"] for item in index.stage(6).values()))
        found = index.search(["examples/gcn.py model forward signature"])
        self.assertTrue(any("def forward(" in item["text"] for item in found.values()))

    def test_method_requires_correct_branch_and_evidence_for_each_item(self):
        case = TRANSFORMER_FIXTURE
        index = SourceIndex(case)
        checks = StaticChecks(index)
        evidence = index.stage(12)
        mask = next(tag for tag, c in evidence.items() if "mask=self.src_mask" in c["text"])
        embedding = next(tag for tag, c in evidence.items() if "self.input_emb = nn.Embedding" in c["text"])
        rnn = next(tag for tag, c in evidence.items() if "self.decoder.weight = self.encoder.weight" in c["text"])
        answer = {"items": [{"status": "active", "code": [mask]}, {"status": "active", "code": [rnn]}]}
        self.assertEqual(validate(case, "method", answer, evidence, {}, checks), "implementation_conflict")
        answer["items"][1]["status"] = "inactive"
        self.assertEqual(validate(case, "method", answer, evidence, {}, checks), "method_2_missing_branch_evidence")
        answer["items"][1]["code"] = [embedding]
        self.assertIsNone(validate(case, "method", answer, evidence, {}, checks))
        self.assertEqual(answer["v"], "active,inactive")
        self.assertEqual([row["item"] for row in answer["mapping"]], [1, 2])

    def test_checks_support_both_pyg_normalization_paths(self):
        for case in load_cases("adapter_fixtures"):
            if case.family == "pyg":
                checks = StaticChecks(SourceIndex(case))
                self.assertEqual(checks.checks["method"][1], "inactive" if "--use_gdc" in case.argv else "active")

    def test_tool_adds_only_corroborated_source_citations(self):
        case = TRANSFORMER_FIXTURE
        index = SourceIndex(case)
        checks = StaticChecks(index)
        evidence = index.stage(12)
        answer = {"items": [{"status": "active", "code": []}, {"status": "active", "code": []}]}
        self.assertEqual(tool_citations(answer, "method", checks, evidence), [])
        answer["items"][1]["status"] = "inactive"
        self.assertTrue(tool_citations(answer, "method", checks, evidence))
        self.assertIsNone(validate(case, "method", answer, evidence, {}, checks))

    def test_static_repair_requires_source_and_does_not_read_reference_labels(self):
        case = TRANSFORMER_FIXTURE
        index = SourceIndex(case)
        checks = StaticChecks(index)
        partial = {tag: item for tag, item in index.stage(12).items() if item["path"] == "paper"}
        unsupported = static_repair("method", checks, partial)
        self.assertEqual(validate(case, "method", unsupported, partial, {}, checks), "method_1_missing_branch_evidence")
        evidence = index.stage(12)
        repaired = static_repair("method", checks, evidence)
        self.assertIsNone(validate(case, "method", repaired, evidence, {}, checks))

    def test_pyg_mapping_cites_propagation_and_the_selected_normalization_guard(self):
        case = next(c for c in load_cases("adapter_fixtures") if c.id == "pyg-stale")
        index = SourceIndex(case)
        checks = StaticChecks(index)
        evidence = index.stage(12)
        wrapper = next(tag for tag, chunk in evidence.items() if "self.conv1(" in chunk["text"])
        answer = {"items": [{"status": "active", "code": [wrapper]}, {"status": "active", "code": [wrapper]}]}
        self.assertTrue(tool_citations(answer, "method", checks, evidence))
        self.assertIsNone(validate(case, "method", answer, evidence, {}, checks))
        self.assertTrue(evidence_check(case, "method", {"evidence": answer["e"]}, evidence))


if __name__ == "__main__":
    unittest.main()
