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

    def test_layer2_topk_budget_and_boundary_exemption(self) -> None:
        from datetime import datetime, timedelta, timezone
        from agent_memory.component import MemoryComponent
        from agent_memory.models import MemoryItem

        tz = timezone(timedelta(hours=8))
        t0 = datetime(2026, 8, 1, 10, 0, tzinfo=tz)
        sp = MemoryComponent(self.tmp / "topk_ns", namespace="topk_ns", profile="general")
        try:
            for i in range(25):
                sp.store.upsert_item(
                    MemoryItem(
                        item_id=f"it_{i:02d}",
                        track="facts",
                        category="preference",
                        subject="user",
                        content=f"User likes coffee style variant number {i} in Tokyo cafe.",
                        observed_at=t0 + timedelta(minutes=i),
                        last_confirmed_at=t0 + timedelta(minutes=i),
                    )
                )
            for b in range(10):
                sp.store.upsert_item(
                    MemoryItem(
                        item_id=f"bnd_{b:02d}",
                        track="constraints",
                        category="hard_boundary",
                        subject="user",
                        content=f"Never mention secret constraint topic {b}.",
                        observed_at=t0,
                        half_life_days=None,
                    )
                )
            for n in range(12):
                sp.store.upsert_item(
                    MemoryItem(
                        item_id=f"note_{n:02d}",
                        track="notes",
                        category="preference",
                        subject="user",
                        content=f"Internal coffee Tokyo cafe style note number {n}.",
                        observed_at=t0 + timedelta(minutes=n),
                        last_confirmed_at=t0 + timedelta(minutes=n),
                    )
                )
            pkt_capped = sp.recall("coffee Tokyo cafe secret constraint topic", now=t0 + timedelta(days=1), max_surface_items=5)
            self.assertEqual(len(pkt_capped.surface_memories), 5)
            # All 10 active matched boundaries preserved (exempt from cap) + 8 capped silent notes = 18
            bnd_silent = [d for d in pkt_capped.silent_grounding if d.item.category == "hard_boundary"]
            note_silent = [d for d in pkt_capped.silent_grounding if d.item.track == "notes"]
            self.assertEqual(len(bnd_silent), 10)
            self.assertEqual(len(note_silent), 8)

            pkt_uncapped = sp.recall("coffee Tokyo cafe", now=t0 + timedelta(days=1), max_surface_items=-1)
            self.assertEqual(len(pkt_uncapped.surface_memories), 25)
            # Compact 1-line date-anchored rendering keeps exact [YYYY-MM-DD] date on L2 cards
            self.assertIn("[2026-08-01]", pkt_capped.rendered_context)
        finally:
            sp.close()

    def test_llm_consolidator_boundary_guard_and_relevant_existing_lookup(self) -> None:
        from datetime import datetime, timedelta, timezone
        from agent_memory.models import Episode, MemoryItem
        from agent_memory.profiles import GENERAL_PROFILE
        from agent_memory.providers import LLMClient, LLMConfig, _normalize_subject, _select_relevant_existing

        self.assertEqual(_normalize_subject("person:Caroline"), "person:caroline")
        self.assertEqual(_normalize_subject("user:Melanie"), "person:melanie")
        self.assertEqual(_normalize_subject("user"), "user")

        tz = timezone(timedelta(hours=8))
        t0 = datetime(2026, 8, 1, 10, 0, tzinfo=tz)
        # Put target item at index 24 (beyond old [:18] blind slice!)
        existing = [
            MemoryItem(
                item_id=f"fill_{i}", track="facts", category="preference", subject="user",
                content=f"Unrelated filler item {i} about gardening.", observed_at=t0,
            )
            for i in range(24)
        ] + [
            MemoryItem(
                item_id="target_caroline", track="facts", category="core_identity", subject="person:caroline",
                content="Caroline gets emotional support from friends.", observed_at=t0, topic_key="support",
            )
        ]
        rel = _select_relevant_existing("Caroline said her mentors and family support her too.", existing, limit=5)
        self.assertEqual(rel[0]["item_id"], "target_caroline")

        # Mock LLM erroneously tagging a benign diet as hard_boundary and an objective fact as notes
        def mock_llm(sys_p: str, usr_p: str, hist: list) -> str:
            return (
                '{"items": ['
                '{"track": "constraints", "category": "hard_boundary", "subject": "person:Evan", '
                '"content": "Evan limits himself to two ginger snaps a day.", "evidence_chunks": ["D1:1"]},'
                '{"track": "notes", "category": "preference", "subject": "person:Evan", '
                '"content": "Evan likes hiking in Yosemite.", "evidence_chunks": ["D1:2"]}'
                ']}'
            )

        client = LLMClient(LLMConfig(mode="openai", base_url="mock://test", api_key="mock", model="m"), custom_callable=mock_llm)
        cons = client.make_llm_consolidator(GENERAL_PROFILE)
        ep = Episode(
            chunk_id="D1:2", session_id="s1", started_at=t0, ended_at=t0, timezone="Asia/Shanghai",
            raw_dialogue="[2026-08-01 10:00 | D1:1] Evan limits himself to two ginger snaps.\n[2026-08-01 10:01 | D1:2] Evan likes hiking.",
        )
        out = cons(ep, [])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].category, "preference")
        self.assertEqual(out[0].track, "facts")
        self.assertEqual(out[0].subject, "person:evan")
        self.assertEqual(out[0].evidence_chunks, ["D1:1"])
        self.assertEqual(out[1].track, "facts")  # demoted out of silent notes!

    def test_chronological_timeline_rendering_and_explicit_iso_event_date(self) -> None:
        from datetime import datetime, timedelta, timezone
        from agent_memory.component import MemoryComponent
        from agent_memory.models import Episode, MemoryItem
        from agent_memory.profiles import GENERAL_PROFILE
        from agent_memory.providers import LLMClient, LLMConfig

        tz = timezone(timedelta(hours=8))
        # 1) Explicit YYYY-MM-DD in LLM output populates event_earliest while fuzzy season stays season
        def mock_llm(sys_p: str, usr_p: str, hist: list) -> str:
            return (
                '{"items": ['
                '{"track": "timeline", "category": "preference", "subject": "person:melanie", '
                '"content": "On 2023-08-13, Melanie bought wooden doll figurines.", "event_raw": "2023-08-13", "evidence_chunks": ["D2:1"]},'
                '{"track": "timeline", "category": "preference", "subject": "user", '
                '"content": "Visited Hokkaido for skiing last winter.", "event_raw": "last winter", "evidence_chunks": ["D2:2"]}'
                ']}'
            )

        client = LLMClient(LLMConfig(mode="openai", base_url="mock://test", api_key="mock", model="m"), custom_callable=mock_llm)
        cons = client.make_llm_consolidator(GENERAL_PROFILE)
        ep = Episode(
            chunk_id="D2:2", session_id="s2",
            started_at=datetime(2023, 8, 14, 10, 0, tzinfo=tz),
            ended_at=datetime(2023, 8, 14, 10, 5, tzinfo=tz),
            timezone="Asia/Shanghai",
            raw_dialogue="Melanie bought wooden doll figurines yesterday; last winter I visited Hokkaido.",
        )
        out = cons(ep, [])
        self.assertEqual(out[0].event_precision, "day")
        self.assertEqual(out[0].event_earliest.strftime("%Y-%m-%d"), "2023-08-13")
        self.assertEqual(out[1].event_precision, "season")

        # 2) Chronological ascending rendering for both L2 cards & L1 raw excerpts (oldest -> newest)
        sp = MemoryComponent(self.tmp / "chrono_ns", namespace="chrono_ns", profile="general")
        try:
            sp.observe("Melanie adopted a puppy in autumn.", session_id="s3", now=datetime(2023, 10, 1, 9, 0, tzinfo=tz), chunk_id="D3:1")
            sp.observe("Melanie painted a sunrise canvas.", session_id="s1", now=datetime(2023, 5, 8, 9, 0, tzinfo=tz), chunk_id="D1:1")
            sp.observe("Melanie visited the pottery studio.", session_id="s2", now=datetime(2023, 7, 15, 9, 0, tzinfo=tz), chunk_id="D2:1")
            sp.store.upsert_item(MemoryItem(
                item_id="late_item", track="facts", category="preference", subject="person:melanie",
                content="Melanie adopted a puppy.", observed_at=datetime(2023, 10, 1, 9, 0, tzinfo=tz),
                event_earliest=datetime(2023, 10, 1, 9, 0, tzinfo=tz), event_precision="day",
            ))
            sp.store.upsert_item(MemoryItem(
                item_id="early_item", track="facts", category="preference", subject="person:melanie",
                content="Melanie painted a sunrise.", observed_at=datetime(2023, 8, 14, 9, 0, tzinfo=tz),
                event_earliest=datetime(2023, 5, 8, 9, 0, tzinfo=tz), event_precision="day",
            ))
            pkt = sp.recall("Melanie puppy sunrise pottery", now=datetime(2023, 11, 1, 9, 0, tzinfo=tz))
            ctx = pkt.rendered_context
            l2_sec, raw_sec = ctx.split("#### 原始对话片段", 1)
            self.assertLess(l2_sec.index("2023-05-08"), l2_sec.index("2023-10-01"))
            self.assertLess(raw_sec.index("2023-05-08"), raw_sec.index("2023-07-15"))
            self.assertLess(raw_sec.index("2023-07-15"), raw_sec.index("2023-10-01"))
        finally:
            sp.close()

    def test_no_generic_topic_mass_supersede_and_archived_historical_recall(self) -> None:
        from datetime import datetime, timedelta, timezone
        from agent_memory.component import MemoryComponent
        from agent_memory.models import Episode, MemoryItem
        from agent_memory.profiles import GENERAL_PROFILE
        from agent_memory.providers import LLMClient, LLMConfig

        tz = timezone(timedelta(hours=8))
        t0 = datetime(2026, 5, 1, 10, 0, tzinfo=tz)
        existing = [
            MemoryItem(
                item_id="old_race", track="timeline", category="preference", subject="person:melanie",
                content="Melanie ran a 5K charity race for mental health in May 2023.",
                observed_at=t0, topic_key="schedule",
            ),
            MemoryItem(
                item_id="old_res", track="facts", category="core_identity", subject="person:melanie",
                content="Melanie lived in Seattle.",
                observed_at=t0, topic_key="residence",
            ),
        ]

        def mock_llm(sys_p: str, usr_p: str, hist: list) -> str:
            return (
                '{"items": ['
                '{"track": "timeline", "category": "preference", "subject": "person:melanie", '
                '"content": "Melanie visited the museum in July 2023.", "topic_key": "schedule", '
                '"conflict_action": "evolution", "target_item_ids": [], "evidence_chunks": ["D2:1"]},'
                '{"track": "facts", "category": "core_identity", "subject": "person:melanie", '
                '"content": "Melanie moved to Chicago.", "topic_key": "residence", '
                '"conflict_action": "evolution", "target_item_ids": [], "evidence_chunks": ["D2:2"]}'
                ']}'
            )

        client = LLMClient(LLMConfig(mode="openai", base_url="mock://test", api_key="mock", model="m"), custom_callable=mock_llm)
        cons = client.make_llm_consolidator(GENERAL_PROFILE)
        ep = Episode(
            chunk_id="D2:2", session_id="s2", started_at=t0 + timedelta(days=30), ended_at=t0 + timedelta(days=30),
            timezone="Asia/Shanghai", raw_dialogue="Melanie visited the museum and moved to Chicago.",
        )
        out = cons(ep, existing)
        # Unrelated generic topic_key="schedule" item must NOT be mass-superseded; singleton "residence" SHOULD be superseded.
        self.assertEqual(existing[0].status, "active")
        self.assertEqual(existing[1].status, "superseded")
        self.assertEqual(len([it for it in out if it.status == "active"]), 2)

        # Archived / past-sunset event: blocked on proactive chat, surfaced on explicit historical recall
        sp = MemoryComponent(self.tmp / "hist_ns", namespace="hist_ns", profile="general")
        try:
            sp.store.upsert_item(MemoryItem(
                item_id="past_evt", track="timeline", category="short_loop", subject="person:melanie",
                content="Melanie has a charity race on 2026-05-10.",
                observed_at=t0, event_earliest=t0 + timedelta(days=9), event_precision="day",
                horizon="upcoming", sunset_at=t0 + timedelta(days=12), status="archived",
            ))
            pkt_proactive = sp.recall("今天天气真不错，周末愉快！", now=t0 + timedelta(days=60))
            self.assertFalse(any(d.item.item_id == "past_evt" for d in pkt_proactive.surface_memories))

            pkt_recall = sp.recall("When did Melanie run the charity race?", now=t0 + timedelta(days=60))
            self.assertTrue(any(d.item.item_id == "past_evt" for d in pkt_recall.surface_memories))
        finally:
            sp.close()


if __name__ == "__main__":
    unittest.main()
