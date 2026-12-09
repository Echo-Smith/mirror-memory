"""Comprehensive unit & integration tests for agent_memory SDK, Profiles, Multi-Namespace, Metadata, JSONL, Affect, Temporal, and Float32 Store."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_memory import (
    GatePolicy,
    MemoryComponent,
    MemoryHub,
    MemoryProfile,
    TrackSpec,
    resolve_profile,
)

TZ_CN = timezone(timedelta(hours=8))


class TestSDKAndProfiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="agent_mem_sdk_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_builtin_and_custom_profiles_render_distinct_markdown_tracks(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            g = hub.space("ns_general", profile="general")
            c = hub.space("ns_companion", profile="companion")
            d = hub.space("ns_coding", profile="coding")

            custom_prof = MemoryProfile(
                name="support_ops",
                description="客服与工单记忆配置",
                tracks=(
                    TrackSpec("cases", "cases.md", "# 客户工单上下文", "> 历史工单事实"),
                    TrackSpec("people", "contacts.md", "# 联系人", "> 客户联系人"),
                    TrackSpec("timeline", "sla.md", "# SLA 时间线", "> 跟进节点"),
                    TrackSpec("rules", "compliance.md", "# 合规红线", "> 不可触碰条款", is_boundary=True),
                    TrackSpec("internal", "handoff.md", "# 内部交接备注", "> 静默参考", silent_only=True),
                ),
                default_track="cases",
                boundary_track="rules",
                process_track="internal",
                timeline_track="timeline",
                people_track="people",
                gate_policy=GatePolicy(),
            )
            custom_space = hub.space("ns_support", profile=custom_prof)

            self.assertEqual(g.read_note("facts")["file"], "facts.md")
            self.assertEqual(c.read_note("profile")["file"], "profile.md")
            self.assertEqual(d.read_note("architecture")["file"], "architecture.md")
            self.assertEqual(custom_space.read_note("cases")["file"], "cases.md")
            self.assertTrue((custom_space.vault_dir / "compliance.md").is_file())
            self.assertEqual(resolve_profile("coding").boundary_track, "constraints")
        finally:
            hub.close()

    def test_strict_namespace_isolation_and_lifecycle(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 6, 1, 10, 0, tzinfo=TZ_CN)
            a = hub.space("user_alice", profile="companion")
            b = hub.space("proj_backend", profile="coding")

            a.observe("我非常喜欢喝冰美式，每天早上都要一杯。", now=t0)
            a.consolidate(now=t0 + timedelta(hours=1))

            b.observe("这个后端仓库用 pytest 跑测试，禁止修改 migrations 目录下的历史文件。", now=t0)
            b.consolidate(now=t0 + timedelta(hours=1))

            pkt_a = a.recall("怎么跑测试和 migrations？", now=t0 + timedelta(days=1))
            pkt_b = b.recall("我平时喜欢喝什么咖啡？", now=t0 + timedelta(days=1))

            self.assertNotIn("pytest", pkt_a.rendered_context)
            self.assertNotIn("migrations", pkt_a.rendered_context)
            self.assertNotIn("冰美式", pkt_b.rendered_context)

            pkt_b_hit = b.recall("修改 migrations 和跑测试要注意什么？", now=t0 + timedelta(days=1))
            self.assertIn("migrations", pkt_b_hit.rendered_context)

            ns_names = [n["namespace"] for n in hub.list_namespaces()]
            self.assertIn("user_alice", ns_names)
            self.assertIn("proj_backend", ns_names)

            self.assertTrue(hub.delete_namespace("proj_backend"))
            self.assertFalse(hub.delete_namespace("nonexistent_ns"))
            ns_names_after = [n["namespace"] for n in hub.list_namespaces()]
            self.assertNotIn("proj_backend", ns_names_after)
        finally:
            hub.close()

    def test_metadata_storage_and_filtering(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 7, 1, 9, 0, tzinfo=TZ_CN)
            sp = hub.space("crm", profile="general")
            sp.observe("客户喜欢喝乌龙茶，预算 80 万。", now=t0, metadata={"tenant": "acme", "region": "cn"})
            sp.observe("另一个客户喜欢喝手冲咖啡，预算 20 万。", now=t0 + timedelta(minutes=5), metadata={"tenant": "beta", "region": "us"})
            sp.consolidate(now=t0 + timedelta(hours=1))

            acme_items = sp.store.list_items(metadata_filter={"tenant": "acme"})
            beta_items = sp.store.list_items(metadata_filter={"tenant": "beta"})
            self.assertEqual(len(acme_items), 1)
            self.assertEqual(len(beta_items), 1)
            self.assertIn("乌龙茶", acme_items[0].content)
            self.assertIn("手冲咖啡", beta_items[0].content)

            pkt = sp.recall("客户预算和茶饮偏好是什么？", now=t0 + timedelta(days=1), metadata_filter={"tenant": "acme"})
            self.assertIn("乌龙茶", pkt.rendered_context)
            self.assertNotIn("手冲咖啡", pkt.rendered_context)
        finally:
            hub.close()

    def test_portable_jsonl_export_import_with_tombstones(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 8, 1, 10, 0, tzinfo=TZ_CN)
            src = hub.space("source_ns", profile="general")
            ep_keep = src.observe("我定居在杭州，平时习惯用 Python 写服务。\u2028保留段落\u2029", now=t0, metadata={"tag": "core"})
            ep_del = src.observe("我其实很讨厌吃香菜，绝对不要推荐香菜。", now=t0 + timedelta(minutes=2))
            src.consolidate(now=t0 + timedelta(hours=1))

            assert ep_keep is not None and ep_del is not None
            forget_res = src.forget(chunk_id=ep_del.chunk_id, now=t0 + timedelta(hours=2))
            self.assertEqual(forget_res["deleted_episode"], ep_del.chunk_id)
            self.assertGreaterEqual(len(forget_res["removed_items"]), 1)

            dump = src.export_jsonl()
            self.assertIn('"record_type": "episode"', dump)
            self.assertIn('"record_type": "tombstone"', dump)
            self.assertNotIn("sk-", dump)

            dst = hub.space("restored_ns", profile="general")
            imp = dst.import_jsonl(dump)
            self.assertGreaterEqual(imp["episodes_imported"], 1)
            self.assertGreaterEqual(imp["items_imported"], 1)
            self.assertGreaterEqual(imp["tombstones_imported"], 1)

            # Verify metadata survived and tombstone prevents resurrection
            restored_items = dst.store.list_items(metadata_filter={"tag": "core"})
            self.assertEqual(len(restored_items), 1)
            self.assertIn("杭州", restored_items[0].content)
            self.assertTrue(dst.store.is_forgotten("我其实很讨厌吃香菜，绝对不要推荐香菜。"))

            # Re-observing the forgotten text must NOT resurrect a structured item after consolidation
            dst.observe("我其实很讨厌吃香菜，绝对不要推荐香菜。", now=t0 + timedelta(days=1))
            dst.consolidate(now=t0 + timedelta(days=1, hours=1))
            all_restored = dst.store.list_items()
            self.assertFalse(any("香菜" in it.content for it in all_restored))
        finally:
            hub.close()

    def test_fuzzy_time_preservation_and_prospective_sunset(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 4, 10, 10, 0, tzinfo=TZ_CN)
            sp = hub.space("temporal_ns", profile="general")
            sp.observe("去年冬天我去了一趟北海道看雪。", now=t0)
            sp.observe("下周三我有一场很重要的技术终面。", now=t0 + timedelta(minutes=5))
            sp.consolidate(now=t0 + timedelta(hours=1))

            items = sp.store.list_items()
            fuzzy_item = next(it for it in items if "北海道" in it.content)
            self.assertEqual(fuzzy_item.event_precision, "season")
            self.assertEqual(fuzzy_item.event_raw, "去年冬天")

            upcoming_item = next(it for it in items if "终面" in it.content)
            self.assertEqual(upcoming_item.horizon, "upcoming")

            # Advance 20 days past due date -> auto-sunset to past_closed
            pkt_later = sp.recall("终面后来怎么样了？", now=t0 + timedelta(days=20))
            updated = sp.store.get_item(upcoming_item.item_id)
            assert updated is not None
            self.assertEqual(updated.horizon, "past_closed")
            self.assertIsNotNone(pkt_later.rendered_context)
        finally:
            hub.close()

    def test_float32_blob_storage_dense_boundary_and_filler_short_circuit(self) -> None:
        embed_calls: list[str] = []

        def fake_embedder(text: str, *, text_type: str = "document") -> list[float]:
            embed_calls.append(text)
            # Semantic vector: cluster "ex/romance/relationship" together despite zero lexical overlap
            low = text.lower()
            if any(w in low for w in ("前任", "感情", "分手", "恋爱", "约会", "相亲", "脱单")):
                return [1.0, 0.0, 0.0, 0.0]
            if any(w in low for w in ("咖啡", "拿铁", "美式")):
                return [0.0, 1.0, 0.0, 0.0]
            return [0.0, 0.0, 1.0, 0.0]

        sp = MemoryComponent(
            self.tmp / "dense_vault",
            namespace="dense_test",
            profile="companion",
            embedder=fake_embedder,
            embedding_sig="fake-4d",
        )
        try:
            t0 = datetime(2026, 5, 1, 10, 0, tzinfo=TZ_CN)
            sp.observe("以前那段分手的前任，我不想再提了。", now=t0)
            sp.observe("我打算周末去相亲，看看能不能脱单。", now=t0 + timedelta(minutes=2))
            sp.consolidate(now=t0 + timedelta(hours=1))

            # Verify binary float32 BLOB stored compactly (4 floats * 4 bytes = 16 bytes)
            row = sp.store.conn.execute(
                "SELECT length(embedding_blob) AS sz FROM memory_items WHERE embedding_blob IS NOT NULL LIMIT 1"
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["sz"], 16)

            # Recall with semantic query near the boundary -> related item must be silenced by dense boundary check
            pkt = sp.recall("周末去相亲约会怎么样？", now=t0 + timedelta(days=1))
            surface_texts = [d.item.content for d in pkt.surface_memories]
            silent_texts = [d.item.content for d in pkt.silent_grounding]
            self.assertFalse(any("相亲" in t for t in surface_texts))
            self.assertTrue(any("前任" in t for t in silent_texts))

            # Filler short-circuit: ZERO embedder calls
            calls_before = len(embed_calls)
            pkt_filler = sp.recall("哈哈", now=t0 + timedelta(days=1, minutes=5))
            self.assertEqual(len(embed_calls), calls_before)
            self.assertEqual(pkt_filler.raw_excerpts, [])
        finally:
            sp.close()

    def test_factual_disputed_vs_companion_affect_shift_and_distressed_guard(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 9, 1, 10, 0, tzinfo=TZ_CN)
            sp = hub.space("companion_case", profile="companion")

            # 1) Factual contradiction (no correction/evolution cue) -> disputed + transparent hedging surface
            sp.observe("我非常爱吃辣，无辣不欢。", now=t0)
            sp.consolidate(now=t0 + timedelta(hours=1))
            sp.observe("我一点都不吃辣，受不了辣椒。", now=t0 + timedelta(days=2))
            sp.consolidate(now=t0 + timedelta(days=2, hours=1))

            disputed_items = [it for it in sp.store.list_items() if it.status == "disputed"]
            self.assertGreaterEqual(len(disputed_items), 1)
            pkt_fact = sp.recall("今晚去吃川菜吃辣怎么样？", now=t0 + timedelta(days=3))
            self.assertIn("存在矛盾·请温和核实", pkt_fact.rendered_context)
            self.assertTrue(any(d.item.status == "disputed" for d in pkt_fact.surface_memories))

            # 2) Emotional arc across days -> affect_shift in Track B (process), NEVER marked disputed!
            sp.observe("今天工作压力太大了，加班到深夜好累好焦虑。", now=t0 + timedelta(days=4))
            sp.consolidate(now=t0 + timedelta(days=4, hours=1))
            sp.observe("连续几天工作都好烦躁，睡不着崩溃了。", now=t0 + timedelta(days=6))
            sp.consolidate(now=t0 + timedelta(days=6, hours=1))

            mood_items = [it for it in sp.store.list_items(tracks=("process",)) if it.category == "transient_mood"]
            self.assertGreaterEqual(len(mood_items), 1)
            # Recurring multi-day stress promoted from 5d -> >=18d half-life
            self.assertGreaterEqual(max((it.half_life_days or 0) for it in mood_items), 18.0)

            # Positive shift on same topic -> emotional arc, still active (NOT disputed!)
            sp.observe("今天工作终于搞定上线了，太开心松了口气！", now=t0 + timedelta(days=7))
            sp.consolidate(now=t0 + timedelta(days=7, hours=1))
            mood_after = sp.store.list_items(tracks=("process",))
            self.assertTrue(all(it.status == "active" for it in mood_after))
            self.assertTrue(any("情绪变化弧线" in it.content for it in mood_after))

            # 3) Distressed Check 4 anti-interruption: unrelated preference should NOT interrupt distressed user
            sp.observe("我平时喜欢喝手冲拿铁咖啡。", now=t0 + timedelta(days=8))
            sp.consolidate(now=t0 + timedelta(days=8, hours=1))
            pkt_sad = sp.recall("今天太难过了，心里好压抑想哭，顺便聊聊吧。", now=t0 + timedelta(days=9))
            self.assertEqual(pkt_sad.current_affect, "distressed")
            self.assertFalse(any("拿铁" in d.item.content for d in pkt_sad.surface_memories))
        finally:
            hub.close()

    def test_assistant_turns_lossless_but_excluded_from_profile_extraction(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 10, 1, 10, 0, tzinfo=TZ_CN)
            sp = hub.space("asst_ns", profile="general")
            sp.observe(
                "我帮你拟好了三个露营地备选方案：安吉竹海营地、莫干山溪畔营地、千岛湖星空营地。",
                role="assistant",
                now=t0,
            )
            cons = sp.consolidate(now=t0 + timedelta(hours=1))
            self.assertEqual(cons["batches_processed"], 0)
            self.assertEqual(len(sp.store.list_items()), 0)

            pkt = sp.recall("你上次帮我列的三个露营地备选方案有哪些？", now=t0 + timedelta(days=2))
            self.assertIn("安吉竹海营地", pkt.rendered_context)
            self.assertIn("[助手历史回复]", pkt.rendered_context)
        finally:
            hub.close()

    def test_same_session_neighbor_expansion_respects_boundaries_and_sessions(self) -> None:
        hub = MemoryHub(self.tmp)
        try:
            t0 = datetime(2026, 11, 1, 10, 0, tzinfo=TZ_CN)
            sp = hub.space("neighbor_ns", profile="general")
            # Session 1: anchor turn + answer turn + adjacent hard boundary
            sp.observe("以前那段分手的前任，我绝对不要再提了。", session_id="s1", now=t0)
            sp.observe("关于明年读研的职业方向规划，你觉得怎么样？", session_id="s1", now=t0 + timedelta(minutes=1))
            sp.observe("去学心理咨询！", session_id="s1", now=t0 + timedelta(minutes=2))
            # Session 2: unrelated turn right after in time, different session
            sp.observe("今天午饭吃了牛肉面。", session_id="s2", now=t0 + timedelta(minutes=3))
            sp.consolidate(now=t0 + timedelta(hours=1))

            pkt = sp.recall("职业方向规划？", now=t0 + timedelta(days=1))
            # Next turn in s1 ("心理咨询") is pulled in as adjacent context
            self.assertIn("心理咨询", pkt.rendered_context)
            self.assertIn("[邻接上下文<-", pkt.rendered_context)
            # Previous turn in s1 is a hard_boundary -> MUST NOT leak into raw excerpts in rendered_context!
            raw_section = pkt.rendered_context.split("#### 原始对话片段", 1)[-1]
            self.assertNotIn("前任", raw_section)
            # Turn in s2 MUST NOT be pulled as neighbor of s1
            self.assertNotIn("牛肉面", pkt.rendered_context)
        finally:
            hub.close()


if __name__ == "__main__":
    unittest.main()
