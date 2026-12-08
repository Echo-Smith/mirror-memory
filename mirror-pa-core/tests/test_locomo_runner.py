"""Unit tests for the anti-hype LoCoMo benchmark runner (parser, scoring, cache, funnel)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.locomo_runner import (
    BenchmarkCache,
    exact_match_score,
    is_abstention,
    parse_evidence_ids,
    parse_locomo_datetime,
    run_locomo_benchmark,
    token_f1_score,
)


class TestLoCoMoRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="locomo_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_evidence_and_datetime_parsers(self) -> None:
        self.assertEqual(parse_evidence_ids(["D8:6; D9:17", "D9:1 D8:6"]), ["D8:6", "D9:17", "D9:1"])
        dt = parse_locomo_datetime("1:56 pm on 8 May, 2023", datetime(2023, 1, 1, tzinfo=timezone.utc))
        self.assertEqual((dt.year, dt.month, dt.day, dt.hour, dt.minute), (2023, 5, 8, 13, 56))

    def test_scoring_and_cache(self) -> None:
        self.assertAlmostEqual(token_f1_score("The 7 May 2023!", "7 May 2023"), 1.0)
        self.assertEqual(exact_match_score("a Mental Health", "mental health"), 1.0)
        self.assertTrue(is_abstention("Not mentioned in the conversation."))
        self.assertFalse(is_abstention("7 May 2023"))

        cache = BenchmarkCache(self.tmp / "cache.db")
        try:
            cache.put_embeddings("sig1", "document", [("hello", [0.1, 0.2])])
            self.assertEqual(cache.get_embedding("sig1", "document", "hello"), [0.1, 0.2])
            cache.put_qa("k1", {"judge_correct": 1.0})
            self.assertEqual(cache.get_qa("k1"), {"judge_correct": 1.0})
        finally:
            cache.close()

    def test_mini_locomo_retrieval_funnel_end_to_end(self) -> None:
        mini = [
            {
                "sample_id": "mini_0",
                "conversation": {
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                    "session_1": [
                        {"speaker": "Caroline", "dia_id": "D1:1", "text": "Hey Mel! I went to the LGBTQ support group yesterday."},
                        {"speaker": "Melanie", "dia_id": "D1:2", "text": "That sounds wonderful, Caroline!"},
                        {"speaker": "Caroline", "dia_id": "D1:3", "text": "I also researched adoption agencies for our family.", "blip_caption": "a notebook with adoption notes"},
                    ],
                },
                "qa": [
                    {"question": "When did Caroline go to the LGBTQ support group?", "answer": "7 May 2023", "evidence": ["D1:1"], "category": 2},
                    {"question": "What did Caroline research?", "answer": "adoption agencies", "evidence": ["D1:3"], "category": 4},
                    {"question": "What car does Melanie drive?", "adversarial_answer": "Tesla", "evidence": ["D1:2"], "category": 5},
                ],
            }
        ]
        data_p = self.tmp / "mini_locomo.json"
        data_p.write_text(json.dumps(mini), encoding="utf-8")

        rep = run_locomo_benchmark(
            data_path=data_p,
            cache_path=self.tmp / "cache.db",
            report_dir=self.tmp / "reports",
            mode="retrieval",
            top_k=4,
            consolidate="none",
            use_embedding=False,
            tag="unit_smoke",
        )
        self.assertEqual(rep["meta"]["qas_evaluated"], 3)
        self.assertEqual(rep["systems"]["mirror_pa_core"]["overall_non_adv"]["any_hit_rate"], 1.0)
        self.assertTrue(Path(rep["_paths"]["json"]).is_file())
        self.assertTrue(Path(rep["_paths"]["markdown"]).is_file())


if __name__ == "__main__":
    unittest.main()
