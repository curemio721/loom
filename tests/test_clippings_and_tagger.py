import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import loom_decision_tagger as tagger  # noqa: E402
import migrate_clippings_frontmatter as migrator  # noqa: E402
import x_likes_apply as apply_mod  # noqa: E402
import x_likes_fetch as fetch_mod  # noqa: E402


class TestDecisionTaggerXDisabled(unittest.TestCase):
    def test_x_scoring_modes_are_disabled_and_never_call_decision1_or_flash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_path = tmp_path / "pending_for_ai.json"
            out_path = tmp_path / "pending_ai_meta.json"

            in_path.write_text(
                json.dumps(
                    [
                        {
                            "id": "1001",
                            "author": "Alice (@alice)",
                            "text": "Deep dive into RLHF and PPO.",
                            "needs_translation": True,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            pre_meta = {"1001": {"translation": "深入剖析 RLHF 与 PPO。"}}
            out_path.write_text(json.dumps(pre_meta, ensure_ascii=False), encoding="utf-8")

            with (
                patch.object(tagger, "X_PENDING_IN", in_path),
                patch.object(tagger, "X_PENDING_OUT", out_path),
                patch.object(
                    tagger,
                    "classify_and_score_decision1",
                    side_effect=AssertionError("gemini-decision-1 must NOT be called for X Likes"),
                ),
                patch.object(
                    tagger,
                    "generate_summary_and_meta",
                    side_effect=AssertionError("Flash API must NOT be called for X Likes"),
                ),
            ):
                res_classify = tagger.run_x_classify_only("", workers=2)
                res_pending = tagger.run_x_pending("", workers=2)

            self.assertTrue(res_classify["disabled"])
            self.assertEqual(res_classify["processed"], 0)
            self.assertTrue(res_pending["disabled"])
            self.assertEqual(res_pending["processed"], 0)
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), pre_meta)

    def test_cli_x_modes_skip_without_api_key(self) -> None:
        for flag in ("--x-classify-only", "--x-pending"):
            buf = io.StringIO()
            with (
                patch.object(sys, "argv", ["loom_decision_tagger.py", flag]),
                patch.object(tagger, "load_config", return_value={}),
                patch.object(
                    tagger,
                    "classify_and_score_decision1",
                    side_effect=AssertionError("must not call Decision 1"),
                ),
                patch.object(
                    tagger,
                    "generate_summary_and_meta",
                    side_effect=AssertionError("must not call Flash"),
                ),
                redirect_stdout(buf),
            ):
                tagger.main()
            out = buf.getvalue()
            self.assertIn("TAGGER_JSON:", out)
            self.assertIn('"disabled": true', out)

    def test_run_rescore_all_excludes_clippings_x(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            clippings = tmp_path / "Clippings"
            (clippings / "X").mkdir(parents=True)
            (clippings / "Web").mkdir(parents=True)

            x_note = clippings / "X" / "2026-12-13 - tweet.md"
            x_original = '---\ntitle: "Tweet"\nread: false\nstar: false\n---\n\nHello X.\n'
            x_note.write_text(x_original, encoding="utf-8")

            web_note = clippings / "Web" / "2026-12-13 - web.md"
            web_note.write_text('---\ntitle: "Web Article"\n---\n\nWeb body.\n', encoding="utf-8")

            report_dir = tmp_path / "cache" / "loom"
            with (
                patch.object(tagger, "CLIPPINGS_ROOT", clippings),
                patch.object(tagger, "DB_PATH", tmp_path / "nonexistent.db"),
                patch.object(tagger.Path, "home", return_value=tmp_path),
                patch.object(
                    tagger,
                    "classify_and_score_decision1",
                    return_value=("AI科研", 8.25, 8.25, 100),
                ) as mock_d1,
            ):
                rep = tagger.run_rescore_all("fake-key", workers=2)

            self.assertEqual(rep["processed"], 1)
            self.assertEqual(mock_d1.call_count, 1)
            # Clippings/X note must remain untouched without priority
            self.assertEqual(x_note.read_text(encoding="utf-8"), x_original)
            self.assertNotIn("priority:", x_note.read_text(encoding="utf-8"))
            # Clippings/Web note was rescored
            web_updated = web_note.read_text(encoding="utf-8")
            self.assertIn("priority: 8.25", web_updated)
            self.assertIn('category: "AI科研"', web_updated)
            self.assertTrue((tmp_path / ".cache" / "loom" / "rescore_report.json").exists())

    def test_run_clippings_untagged_keeps_non_x_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clippings = Path(tmp) / "Clippings"
            (clippings / "X").mkdir(parents=True)
            (clippings / "Web").mkdir(parents=True)
            (clippings / "Others").mkdir(parents=True)

            x_note = clippings / "X" / "2026-12-13 - tweet.md"
            x_original = '---\ntitle: "Tweet"\nread: false\nstar: false\n---\n\nHello X.\n'
            x_note.write_text(x_original, encoding="utf-8")

            web_note = clippings / "Web" / "2026-12-13 - web.md"
            web_note.write_text('---\ntitle: "Web Note"\n---\n\nSome content.\n', encoding="utf-8")

            with (
                patch.object(tagger, "CLIPPINGS_ROOT", clippings),
                patch.object(
                    tagger,
                    "classify_and_score_decision1",
                    return_value=("工具与资源", 7.5, 7.5, 80),
                ) as mock_d1,
                patch.object(
                    tagger,
                    "generate_summary_and_meta",
                    return_value=({"summary": "实用工具简介"}, 50, 20),
                ) as mock_sum,
            ):
                totals = tagger.run_clippings_untagged("fake-key", workers=2)

            self.assertEqual(totals["processed"], 1)
            self.assertEqual(mock_d1.call_count, 1)
            self.assertEqual(mock_sum.call_count, 1)
            self.assertEqual(x_note.read_text(encoding="utf-8"), x_original)
            web_updated = web_note.read_text(encoding="utf-8")
            self.assertIn('category: "工具与资源"', web_updated)
            self.assertIn("priority: 7.5", web_updated)
            self.assertIn('summary: "实用工具简介"', web_updated)


class TestXLikesFetchTranslationQueue(unittest.TestCase):
    def test_build_pending_translation_items_only_includes_non_chinese_text(self) -> None:
        fetched = [
            {
                "tweet_id": "1",
                "author": "Alice (@alice)",
                "published": "2026-12-13",
                "lang": "en",
                "text": "Deep dive into multi-agent orchestration.",
                "quote": {"author": "Bob (@bob)", "text": "Quoted text should not pollute translation input"},
                "article": {"title": "Article", "preview": "Preview"},
            },
            {
                "tweet_id": "2",
                "author": "Zhang (@zhang)",
                "published": "2026-12-13",
                "lang": "zh",
                "text": "这是一条中文推文，不需要进入翻译队列。",
            },
            {
                "tweet_id": "3",
                "author": "Media (@media)",
                "published": "2026-12-13",
                "lang": "und",
                "text": "https://t.co/xyz",
            },
            {
                "tweet_id": "4",
                "author": "Empty (@empty)",
                "published": "2026-12-13",
                "lang": "en",
                "text": "   ",
            },
            {
                "tweet_id": "5",
                "author": "Ken (@ken)",
                "published": "2026-12-13",
                "lang": "ja",
                "text": "新しい推論フレームワークを公開しました。",
            },
        ]

        items = fetch_mod.build_pending_translation_items(fetched)
        self.assertEqual([it["id"] for it in items], ["1", "5"])
        self.assertTrue(all(it["needs_translation"] is True for it in items))
        self.assertEqual(items[0]["text"], "Deep dive into multi-agent orchestration.")
        self.assertNotIn("引用", items[0]["text"])
        self.assertNotIn("长文", items[0]["text"])


class TestXLikesApplySchema(unittest.TestCase):
    def test_write_tweet_and_article_no_priority_preserves_unescaped_article_title_and_translation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            notes_dir = tmp_path / "Clippings" / "X"
            attach_dir = tmp_path / "Attachments" / "x"

            tweet = {
                "tweet_id": "999001",
                "author": "Tester (@tester)",
                "url": "https://x.com/tester/status/999001",
                "published": "2026-12-12",
                "saved": "2026-12-13",
                "text": "Hello world",
                "lang": "en",
                "images": [],
                "videos": [{"url": "https://video.example/v.mp4", "thumbnail_url": "https://img.example/t.jpg"}],
                "article": {
                    "article_id": "art_999001",
                    "title": "A &amp; B: Test X Article",
                    "full_text": "Article body paragraph one.\n\nArticle body paragraph two.",
                    "preview": "Preview text",
                },
            }
            # Even if legacy ai dict contains title/priority/summary/status, they must be ignored
            ai = {
                "title": "AI 生成的标题不应覆盖长文原标题",
                "category": "AI与Agent",
                "priority": 9.5,
                "status": "unread",
                "translation": "你好，世界",
                "summary": "should be ignored",
            }

            with (
                patch.object(apply_mod, "OUT_NOTES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ARTICLES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ATTACH_DIR", attach_dir),
            ):
                out_path, synced_ids = apply_mod.write_tweet(tweet, ai)

            self.assertEqual(synced_ids, ["999001", "art_999001"])

            tweet_md = out_path.read_text(encoding="utf-8")
            self.assertIn('title: "A & B: Test X Article"\n', tweet_md)
            self.assertIn("read: false\n", tweet_md)
            self.assertIn("star: false\n", tweet_md)
            self.assertNotIn("priority:", tweet_md)
            self.assertNotIn("status:", tweet_md)
            self.assertNotIn("summary:", tweet_md)
            self.assertNotIn("**AI 摘要**", tweet_md)
            self.assertIn("你好，世界", tweet_md)
            self.assertIn("<video src=", tweet_md)
            self.assertIn("> [!note]- 查看原文（英文）", tweet_md)

            art_path = notes_dir / "2026-12-12 - A & B Test X Article.md"
            self.assertTrue(art_path.exists())
            art_md = art_path.read_text(encoding="utf-8")
            self.assertIn('title: "A & B: Test X Article"\n', art_md)
            self.assertIn("Article body paragraph one.\n\nArticle body paragraph two.", art_md)
            self.assertIn("read: false\n", art_md)
            self.assertIn("star: false\n", art_md)
            self.assertNotIn("priority:", art_md)
            self.assertNotIn("status:", art_md)
            self.assertNotIn("summary:", art_md)
            self.assertNotIn("**AI 摘要**", art_md)

    def test_deterministic_soft_truncate_titles_zh_and_en(self) -> None:
        # Chinese: strip RT / @mention / URL, prefer newline boundary
        zh_newline = "RT @alice: https://t.co/abc 今天开源了一个多智能体编排框架\n它支持并行子任务与自动化测试，欢迎试用。"
        self.assertEqual(apply_mod.soft_truncate_title(zh_newline), "今天开源了一个多智能体编排框架")

        # Chinese: prefer period boundary within 30 chars
        zh_period = "@bob 刚刚发布的新模型在代码评测上大幅领先。很多细节值得我们从底层架构重新审视一遍。"
        self.assertEqual(apply_mod.soft_truncate_title(zh_period), "刚刚发布的新模型在代码评测上大幅领先")

        # Chinese: prefer comma boundary when no period
        zh_comma = "https://x.com/foo/bar 我们花了一周把整个推理引擎重写了一遍，吞吐量直接提升了三倍并且延迟减半"
        self.assertEqual(apply_mod.soft_truncate_title(zh_comma), "我们花了一周把整个推理引擎重写了一遍")

        # Chinese: long string without punctuation lands in 25~30 chars
        zh_long = "关于大语言模型推理阶段显存优化与键值缓存压缩技术的工程实践完整总结报告"
        zh_res = apply_mod.soft_truncate_title(zh_long)
        self.assertGreaterEqual(len(zh_res), 25)
        self.assertLessEqual(len(zh_res), 30)

        # English: strip RT / @mention / URL and cut on complete word boundary within 50~60 chars
        en_text = (
            "RT @karpathy: https://arxiv.org/abs/1234 "
            "Building reliable multi-agent workflows with Claude Code architecture and orchestration"
        )
        en_res = apply_mod.soft_truncate_title(en_text)
        self.assertEqual(en_res, "Building reliable multi-agent workflows with Claude Code")
        self.assertGreaterEqual(len(en_res), 50)
        self.assertLessEqual(len(en_res), 60)

    def test_soft_truncate_does_not_split_versions_decimals_or_times(self) -> None:
        # Chinese with version number Qwen3.5 inside [14, 30] must NOT cut to "Qwen3"
        zh_qwen = "刚刚深度实测了开源大模型 Qwen3.5 在复杂编程任务上的完整表现与推理速度分析"
        qwen_res = apply_mod.soft_truncate_title(zh_qwen)
        self.assertIn("Qwen3.5", qwen_res)
        self.assertFalse(qwen_res.endswith("Qwen3"))

        # Chinese with Claude 3.7 decimal inside [14, 30] must NOT cut to "Claude 3"
        zh_claude = "昨晚发布的重磅模型 Claude 3.7 在长上下文与代理编程能力上带来了显著跃升"
        claude_res = apply_mod.soft_truncate_title(zh_claude)
        self.assertIn("Claude 3.7", claude_res)
        self.assertFalse(claude_res.endswith("Claude 3"))

        # Chinese with time 10:30 inside [15, 30] must NOT cut to "10"
        zh_time = "明天上午北京时间 10:30 我们将直播开源全新的多智能体编排框架与实测演示"
        time_res = apply_mod.soft_truncate_title(zh_time)
        self.assertIn("10:30", time_res)
        self.assertFalse(time_res.endswith("10"))

        # English with Qwen3.5 straddling the 60-char boundary must NOT cut to "Qwen3"
        en_ver = "A comprehensive benchmark comparing open-weights model Qwen3.5 against frontier models today"
        en_res = apply_mod.soft_truncate_title(en_ver)
        self.assertFalse(en_res.endswith("Qwen3"))
        self.assertLessEqual(len(en_res), 60)

    def test_filename_safety_and_collision_avoidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            notes_dir = tmp_path / "Clippings" / "X"
            attach_dir = tmp_path / "Attachments" / "x"

            base_tweet = {
                "author": "Dev (@dev)",
                "url": "https://x.com/dev/status/111111",
                "published": "2026-12-13",
                "saved": "2026-12-13",
                "lang": "en",
                "text": "@alice https://example.com Building reliable multi-agent workflows: part 1/2? *demo*",
                "images": [],
                "videos": [],
                "article": None,
            }
            tw1 = {**base_tweet, "tweet_id": "111111"}
            tw2 = {**base_tweet, "tweet_id": "222222", "url": "https://x.com/dev/status/222222"}

            with (
                patch.object(apply_mod, "OUT_NOTES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ARTICLES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ATTACH_DIR", attach_dir),
            ):
                p1, _ = apply_mod.write_tweet(tw1, {"title": "AI 标题应被忽略"})
                p2, _ = apply_mod.write_tweet(tw2, {})
                # Re-writing tw1 should reuse p1 (idempotent)
                p1_again, _ = apply_mod.write_tweet(tw1, {})

            self.assertEqual(p1, p1_again)
            self.assertNotEqual(p1, p2)
            self.assertTrue(p1.exists() and p2.exists())
            for ch in r'\/:*?"<>|':
                self.assertNotIn(ch, p1.name)
                self.assertNotIn(ch, p2.name)
            self.assertIn("Building reliable multi-agent workflows", p1.name)
            self.assertIn("(22222)", p2.name)


class TestObsidianBasesNoPriorityDependency(unittest.TestCase):
    def test_clippings_bases_removed_priority_and_sort_by_published(self) -> None:
        import yaml

        base_files = [
            apply_mod.VAULT_ROOT / "Clippings" / "收藏库.base",
            apply_mod.VAULT_ROOT / "Clippings" / "收藏侧栏导航.base",
        ]
        missing = [str(bf) for bf in base_files if not bf.exists()]
        if missing:
            self.skipTest(f"Obsidian vault base file(s) not present locally: {', '.join(missing)}")

        for bf in base_files:
            raw = bf.read_text(encoding="utf-8")
            self.assertNotIn("priority", raw, f"{bf.name} still references priority")
            data = yaml.safe_load(raw)
            self.assertIsInstance(data, dict)
            views = data.get("views") or []
            self.assertGreater(len(views), 0)
            for v in views:
                sorts = v.get("sort") or []
                sort_props = [s.get("property") for s in sorts]
                self.assertIn("published", sort_props, f"{bf.name} view {v.get('name')} missing published sort")
                for s in sorts:
                    if s.get("property") == "published":
                        self.assertEqual(s.get("direction"), "DESC")


class TestMigrateClippingsFrontmatter(unittest.TestCase):
    def test_migration_and_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Clippings"
            (root / "X").mkdir(parents=True)
            (root / "Others").mkdir(parents=True)
            (root / ".hidden").mkdir(parents=True)

            f_unread = root / "X" / "2026-12-01 - unread.md"
            f_unread.write_text(
                "---\n"
                'title: "Unread Note"\n'
                'summary: "Old summary"\n'
                "priority: 7.50\n"
                "status: unread\n"
                "tags:\n"
                "  - clippings/x\n"
                "---\n\n"
                "# Unread Note\n\n"
                "> **作者**：Alice · **发布**：2026-12-01 · [查看原帖](https://x.com/a/status/1)<br>**AI 摘要**：Old summary\n\n"
                "Body text.\n",
                encoding="utf-8",
            )

            f_read_promoted = root / "Others" / "2026-12-02 - read.md"
            f_read_promoted.write_text(
                "---\n"
                'title: "Read Promoted"\n'
                'summary: "Summary"\n'
                "status: read\n"
                "loom_rag: true\n"
                "---\n\n"
                "Content.\n",
                encoding="utf-8",
            )

            f_plain = root / "Others" / "plain.md"
            f_plain.write_text("# Plain Note\n\nNo frontmatter.\n", encoding="utf-8")

            (root / ".hidden" / "skip.md").write_text("# Hidden", encoding="utf-8")

            dry = migrator.migrate_directory(root, dry_run=True, samples=0)
            self.assertEqual(dry["total_files"], 3)
            self.assertIn("status: unread", f_unread.read_text(encoding="utf-8"))

            res1 = migrator.migrate_directory(root, dry_run=False, samples=0)
            self.assertEqual(res1["per_dir"]["X"]["changed"], 1)
            self.assertEqual(res1["per_dir"]["Others"]["changed"], 2)

            t_unread = f_unread.read_text(encoding="utf-8")
            self.assertIn("read: false\n", t_unread)
            self.assertIn("star: false\n", t_unread)
            self.assertNotIn("status:", t_unread)
            self.assertNotIn("summary:", t_unread)
            self.assertNotIn("**AI 摘要**", t_unread)
            self.assertIn("> **作者**：Alice · **发布**：2026-12-01 · [查看原帖](https://x.com/a/status/1)\n", t_unread)

            t_read = f_read_promoted.read_text(encoding="utf-8")
            self.assertIn("read: true\n", t_read)
            self.assertIn("star: true\n", t_read)
            self.assertNotIn("status:", t_read)
            self.assertNotIn("summary:", t_read)

            t_plain = f_plain.read_text(encoding="utf-8")
            self.assertTrue(t_plain.startswith("---\ntitle: \"plain\"\nread: false\nstar: false\n---\n\n"))

            # Idempotency check
            res2 = migrator.migrate_directory(root, dry_run=False, samples=0)
            self.assertEqual(res2["per_dir"]["X"]["changed"], 0)
            self.assertEqual(res2["per_dir"]["Others"]["changed"], 0)


if __name__ == "__main__":
    unittest.main()
