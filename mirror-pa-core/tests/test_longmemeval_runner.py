"""Unit tests for the anti-hype LongMemEval-S benchmark runner."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import timezone
from pathlib import Path

from agent_memory.providers import EmbeddingClient, EmbeddingConfig, LLMClient, LLMConfig
from benchmarks.longmemeval_runner import (
    load_longmemeval,
    parse_lme_datetime,
    run_longmemeval_benchmark,
    select_stratified,
)


class TestLongMemEvalRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="lme_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_chronological_session_sorting_and_date_parser(self) -> None:
        dt = parse_lme_datetime("2023/05/20 (Sat) 02:21", None)  # type: ignore[arg-type]
        self.assertEqual((dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.tzinfo), (2023, 5, 20, 2, 21, timezone.utc))

        sample = [
            {
                "question_id": "q_ku_1",
                "question_type": "knowledge-update",
                "question": "What city do I live in now?",
                "answer": "Seattle",
                "question_date": "2023/06/10 (Sat) 12:00",
                "answer_session_ids": ["s_new"],
                # Intentionally out of order to verify chronological sorting!
                "haystack_session_ids": ["s_new", "s_old"],
                "haystack_dates": ["2023/06/01 (Thu) 10:00", "2023/05/01 (Mon) 10:00"],
                "haystack_sessions": [
                    [{"role": "user", "content": "I moved to Seattle last week.", "has_answer": True}],
                    [{"role": "user", "content": "I live in Austin right now.", "has_answer": False}],
                ],
            }
        ]
        p = self.tmp / "lme_order.json"
        p.write_text(json.dumps(sample), encoding="utf-8")
        qs = load_longmemeval(p)
        self.assertEqual(len(qs), 1)
        self.assertEqual([t.session_id for t in qs[0].turns], ["s_old", "s_new"])
        self.assertEqual(qs[0].answer_chunk_ids, ["s_new__t0"])

    def test_stratified_and_full_end_to_end_with_cache_reuse(self) -> None:
        raw = [
            {
                "question_id": "q_asst_1",
                "question_type": "single-session-assistant",
                "question": "Which camping spot did you recommend to me?",
                "answer": "Pine Ridge Campground",
                "question_date": "2023/06/15 (Thu) 18:00",
                "answer_session_ids": ["s_camp"],
                "haystack_session_ids": ["s_camp", "s_noise"],
                "haystack_dates": ["2023/06/01 (Thu) 09:00", "2023/06/02 (Fri) 09:00"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "Can you recommend a quiet camping spot near the lake?"},
                        {"role": "assistant", "content": "I recommend Pine Ridge Campground for a quiet lakeside trip.", "has_answer": True},
                    ],
                    [
                        {"role": "user", "content": "What is the capital of France?"},
                        {"role": "assistant", "content": "Paris is the capital of France."},
                    ],
                ],
            },
            {
                "question_id": "q_abs_1_abs",
                "question_type": "single-session-user",
                "question": "What is my dog's name?",
                "answer": "Not mentioned",
                "question_date": "2023/06/15 (Thu) 18:00",
                "answer_session_ids": [],
                "haystack_session_ids": ["s_noise"],
                "haystack_dates": ["2023/06/02 (Fri) 09:00"],
                "haystack_sessions": [
                    [{"role": "user", "content": "I like hiking on weekends."}],
                ],
            },
        ]
        p = self.tmp / "lme_mini.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        self.assertEqual(len(select_stratified(load_longmemeval(p), 2)), 2)

        emb_calls = [0]

        def fake_emb_fn(texts: list[str], text_type: str) -> list[list[float]]:
            emb_calls[0] += 1
            return [
                [1.0, 0.0, 0.0, 0.0] if ("camp" in t.lower() or "pine" in t.lower()) else [0.0, 1.0, 0.0, 0.0]
                for t in texts
            ]

        def fake_llm_fn(sys_p: str, user_p: str, hist: list[dict]) -> str:
            if "JSON verdict:" in user_p:
                return '{"verdict": "CORRECT", "reason": "matched"}'
            if "dog" in user_p.lower():
                return "Not mentioned."
            return "Pine Ridge Campground"

        emb = EmbeddingClient(EmbeddingConfig(enabled=True, api_key="mock", model="fake", dimensions=4), custom_embedder=fake_emb_fn)
        llm = LLMClient(LLMConfig(mode="openai", base_url="mock://private.relay/v1", api_key="mock", model="fake-llm"), custom_callable=fake_llm_fn)
        cache_p = self.tmp / "lme_cache.db"

        rep1 = run_longmemeval_benchmark(
            data_path=p,
            cache_path=cache_p,
            report_dir=self.tmp / "reports",
            mode="full",
            top_k=4,
            rag_top_k=6,
            consolidate="none",
            workers=2,
            progress=False,
            tag="unit_full",
            llm_client_override=llm,
            embedding_client_override=emb,
        )
        self.assertEqual(rep1["meta"]["llm_model"], "fake-llm")
        self.assertNotIn("private.relay", json.dumps(rep1))
        self.assertEqual(rep1["systems"]["mirror_pa_core"]["overall_all"]["judge_acc"], 1.0)
        self.assertEqual(rep1["systems"]["mirror_pa_core"]["abstention"]["judge_acc"], 1.0)
        self.assertEqual(emb_calls[0], 2)  # 1 doc batch + 1 query batch

        # Second run reuses 100% embeddings & Pure-RAG answers
        rep2 = run_longmemeval_benchmark(
            data_path=p,
            cache_path=cache_p,
            report_dir=self.tmp / "reports",
            mode="full",
            top_k=4,
            rag_top_k=6,
            consolidate="offline",
            workers=2,
            progress=False,
            tag="unit_cons_reuse",
            llm_client_override=llm,
            embedding_client_override=emb,
        )
        self.assertGreaterEqual(rep2["telemetry"]["qa_cache_hits"], 2)


if __name__ == "__main__":
    unittest.main()
