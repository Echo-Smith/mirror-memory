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
            progress=False,
            tag="unit_smoke",
        )
        self.assertEqual(rep["meta"]["qas_evaluated"], 3)
        self.assertEqual(rep["systems"]["mirror_pa_core"]["overall_non_adv"]["any_hit_rate"], 1.0)
        self.assertTrue(Path(rep["_paths"]["json"]).is_file())
        self.assertTrue(Path(rep["_paths"]["markdown"]).is_file())

    def test_concurrent_full_mode_with_batched_embedding_and_cache_reuse(self) -> None:
        from agent_memory.providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig

        batch_calls = [0]

        def fake_embed_fn(texts: list[str], text_type: str) -> list[list[float]]:
            batch_calls[0] += 1
            out = []
            for t in texts:
                low = t.lower()
                if "lgbtq" in low or "support" in low:
                    out.append([1.0, 0.0, 0.0, 0.0])
                elif "adoption" in low or "research" in low:
                    out.append([0.0, 1.0, 0.0, 0.0])
                else:
                    out.append([0.0, 0.0, 1.0, 0.0])
            return out

        def fake_llm_fn(system_prompt: str, user_prompt: str, history: list[dict]) -> str:
            if "JSON verdict:" in user_prompt:
                return '{"verdict": "CORRECT", "reason": "matched"}'
            if "car" in user_prompt.lower():
                return "Not mentioned."
            if "lgbtq" in user_prompt.lower():
                return "7 May 2023"
            return "adoption agencies"

        fake_emb = EmbeddingClient(
            EmbeddingConfig(enabled=True, api_key="mock", model="fake-emb", dimensions=4),
            custom_embedder=fake_embed_fn,
        )
        fake_llm = LLMClient(
            LLMConfig(mode="openai", base_url="mock://local", api_key="mock", model="fake-llm"),
            custom_callable=fake_llm_fn,
        )

        mini = [
            {
                "sample_id": "mini_full",
                "conversation": {
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                    "session_1": [
                        {"speaker": "Caroline", "dia_id": "D1:1", "text": "I went to the LGBTQ support group yesterday."},
                        {"speaker": "Caroline", "dia_id": "D1:2", "text": "I researched adoption agencies."},
                    ],
                },
                "qa": [
                    {"question": "When did Caroline go to the LGBTQ support group?", "answer": "7 May 2023", "evidence": ["D1:1"], "category": 2},
                    {"question": "What did Caroline research?", "answer": "adoption agencies", "evidence": ["D1:2"], "category": 4},
                    {"question": "What car does Melanie drive?", "adversarial_answer": "Tesla", "evidence": ["D1:1"], "category": 5},
                ],
            }
        ]
        data_p = self.tmp / "mini_full.json"
        data_p.write_text(json.dumps(mini), encoding="utf-8")
        cache_p = self.tmp / "full_cache.db"

        rep1 = run_locomo_benchmark(
            data_path=data_p,
            cache_path=cache_p,
            report_dir=self.tmp / "reports",
            mode="full",
            top_k=4,
            workers=4,
            progress=False,
            tag="full_run1",
            llm_client_override=fake_llm,
            embedding_client_override=fake_emb,
        )
        self.assertEqual(rep1["systems"]["mirror_pa_core"]["overall_non_adv"]["judge_acc"], 1.0)
        self.assertEqual(rep1["systems"]["mirror_pa_core"]["by_category"]["adversarial"]["judge_acc"], 1.0)
        # 2 batched calls total (1 doc batch + 1 query batch) instead of per-turn/per-query calls!
        self.assertEqual(batch_calls[0], 2)

        # Second run hits 100% disk cache -> 0 new embedding API calls & 100% QA cache hits!
        rep2 = run_locomo_benchmark(
            data_path=data_p,
            cache_path=cache_p,
            report_dir=self.tmp / "reports",
            mode="full",
            top_k=4,
            workers=4,
            progress=False,
            tag="full_run2",
            llm_client_override=fake_llm,
            embedding_client_override=fake_emb,
        )
        self.assertEqual(batch_calls[0], 2)
        self.assertEqual(rep2["telemetry"]["qa_cache_hits"], 6)

    def test_parallel_multi_conversation_consolidation_and_vault_cache(self) -> None:
        from agent_memory.providers import LLMClient, LLMConfig

        cons_calls = [0]

        def fake_llm_fn(system_prompt: str, user_prompt: str, history: list[dict]) -> str:
            if "离线睡眠巩固引擎" in system_prompt:
                cons_calls[0] += 1
                return json.dumps({
                    "items": [{
                        "track": "facts",
                        "category": "preference",
                        "subject": "person:Alice",
                        "content": "Alice likes espresso.",
                        "event_raw": None,
                        "horizon": "past_closed",
                        "topic_key": "drink_preference",
                        "conflict_action": "none",
                        "target_item_ids": [],
                    }]
                })
            if "JSON verdict:" in user_prompt:
                return '{"verdict": "CORRECT", "reason": "ok"}'
            return "espresso"

        convs_data = [
            {
                "sample_id": f"par_conv_{i}",
                "conversation": {
                    "session_1_date_time": "1:00 pm on 8 May, 2023",
                    "session_1": [
                        {"speaker": "Alice", "dia_id": "D1:1", "text": f"I love drinking espresso number {i}."},
                    ],
                },
                "qa": [
                    {"question": "What does Alice like to drink?", "answer": "espresso", "evidence": ["D1:1"], "category": 4},
                ],
            }
            for i in range(3)
        ]
        data_p = self.tmp / "par_convs.json"
        data_p.write_text(json.dumps(convs_data), encoding="utf-8")
        cache_p = self.tmp / "par_cache.db"
        fake_llm = LLMClient(
            LLMConfig(mode="openai", base_url="mock://local", api_key="mock", model="fake-llm"),
            custom_callable=fake_llm_fn,
        )

        rep1 = run_locomo_benchmark(
            data_path=data_p,
            cache_path=cache_p,
            report_dir=self.tmp / "reports",
            mode="full",
            consolidate="online",
            top_k=4,
            workers=3,
            progress=False,
            tag="par_run1",
            llm_client_override=fake_llm,
        )
        self.assertEqual(cons_calls[0], 3)
        self.assertEqual(rep1["telemetry"]["pa_active_items_total"], 3)
        self.assertIn("paired_significance", rep1)
        self.assertEqual(len(rep1["per_qa_paired"]), 3)

        # Second run reuses all 3 consolidated vaults from cache -> 0 new consolidation calls!
        rep2 = run_locomo_benchmark(
            data_path=data_p,
            cache_path=cache_p,
            report_dir=self.tmp / "reports",
            mode="full",
            consolidate="online",
            top_k=4,
            workers=3,
            progress=False,
            tag="par_run2",
            llm_client_override=fake_llm,
        )
        self.assertEqual(cons_calls[0], 3)
        self.assertEqual(rep2["telemetry"]["pa_active_items_total"], 3)


if __name__ == "__main__":
    unittest.main()
