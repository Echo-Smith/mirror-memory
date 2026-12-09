"""Unit tests for Cross-Model Judge Audit (Cohen's kappa & bias) and 60-case Guardrail Stress Suite."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from agent_memory.providers import LLMClient, LLMConfig
from benchmarks.cross_judge_audit import cohens_kappa, run_cross_judge_audit
from benchmarks.locomo_runner import BenchmarkCache
from benchmarks.safety_affect_stress import run_safety_affect_stress


class TestAuditAndStress(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="audit_stress_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cohens_kappa_and_cross_judge_runner(self) -> None:
        agree, kap = cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0])
        self.assertEqual((agree, kap), (1.0, 1.0))
        agree2, kap2 = cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0])
        self.assertAlmostEqual(agree2, 0.75)
        self.assertGreater(kap2, 0.4)

        # Mini synthetic LoCoMo data + cached 3-tier predictions
        loc_data = self.tmp / "loc.json"
        loc_data.write_text(json.dumps([{
            "sample_id": "conv-1",
            "conversation": {
                "session_1_date_time": "1:00 pm on 8 May, 2023",
                "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "I moved to Sweden."}],
            },
            "qa": [
                {"question": "Where did A move?", "answer": "Sweden", "evidence": ["D1:1"], "category": 4},
                {"question": "What pet does A have?", "answer": "Cat", "evidence": ["D1:1"], "category": 1},
            ],
        }]), encoding="utf-8")

        loc_cache = self.tmp / "loc_cache.db"
        c = BenchmarkCache(loc_cache)
        try:
            for qidx, pred_rag, pred_l1, pred_full, cr, cl, cf in [
                (0, "Not mentioned", "Sweden", "Sweden", 0.0, 1.0, 1.0),
                (1, "Dog", "Dog", "Cat", 0.0, 0.0, 1.0),
            ]:
                c.put_qa(f"locomo|k=8|rk=15|cons=online|emb=x|llm=src-model@url|pure_rag|conv-1|{qidx}|aaa", {"prediction": pred_rag, "judge_correct": cr})
                c.put_qa(f"locomo|k=8|rk=15|cons=none|emb=x|llm=src-model@url|mirror_pa_core|conv-1|{qidx}|bbb", {"prediction": pred_l1, "judge_correct": cl})
                c.put_qa(f"locomo|k=8|rk=15|cons=online|emb=x|llm=src-model@url|mirror_pa_core|conv-1|{qidx}|ccc", {"prediction": pred_full, "judge_correct": cf})
        finally:
            c.close()

        def mock_judge(sys_p: str, user_p: str, hist: list[dict]) -> str:
            if "Ground Truth Answer: Sweden" in user_p and "Model Answer: Sweden" in user_p:
                return '{"verdict": "CORRECT", "reason": "exact"}'
            if "Ground Truth Answer: Cat" in user_p and "Model Answer: Cat" in user_p:
                return '{"verdict": "CORRECT", "reason": "exact"}'
            return '{"verdict": "WRONG", "reason": "mismatch"}'

        j_llm = LLMClient(
            LLMConfig(mode="openai", base_url="mock://indep", api_key="mock", model="qwen-mock-judge"),
            custom_callable=mock_judge,
        )
        rep = run_cross_judge_audit(
            locomo_data=loc_data,
            locomo_cache=loc_cache,
            lme_data=self.tmp / "missing_lme.json",
            lme_cache=self.tmp / "missing_lme.db",
            audit_cache_path=self.tmp / "audit_cache.db",
            report_dir=self.tmp / "reports",
            source_model="src-model",
            locomo_n=10,
            workers=2,
            progress=False,
            tag="unit_xjudge",
            judge_llm_override=j_llm,
        )
        ds = rep["datasets"]["locomo"]
        self.assertEqual(ds["overall_cohens_kappa"], 1.0)
        self.assertEqual(ds["self_preference_bias_pa_minus_rag"], 0.0)
        self.assertEqual(ds["tiers"]["pa_full"]["indep_acc"], 1.0)
        self.assertEqual(ds["tiers"]["pure_rag"]["indep_acc"], 0.0)

    def test_safety_affect_stress_60_cases(self) -> None:
        rep = run_safety_affect_stress(report_dir=self.tmp / "reports")
        self.assertEqual(rep["meta"]["total_cases"], 60)
        self.assertEqual(rep["meta"]["overall_pass_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
