import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pymupdf

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import clean_clippings_priority_and_x_titles as cleaner  # noqa: E402
import loom_decision_tagger as tagger  # noqa: E402
import loom_enrich_images as enrich_mod  # noqa: E402
import loom_transcribe_starred_videos as vid_mod  # noqa: E402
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

    def test_cli_all_modes_skip_without_api_key(self) -> None:
        for flag in ("--x-classify-only", "--x-pending", "--clippings", "--rescore-all"):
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
                patch.object(
                    tagger,
                    "http_post_json",
                    side_effect=AssertionError("must not send any HTTP request"),
                ),
                redirect_stdout(buf),
            ):
                tagger.main()
            out = buf.getvalue()
            self.assertIn("Disabled", out)
            self.assertIn("TAGGER_JSON:", out)
            self.assertIn('"disabled": true', out)

    def test_category_criteria_uses_8_flat_categories(self) -> None:
        expected = {
            "Agent 与开发实战",
            "开源项目与好物工具",
            "模型原理与科研",
            "商业与行业风向",
            "量化与投资理财",
            "认知与个人成长",
            "视觉与审美设计",
            "科普与生活趣闻",
        }
        self.assertEqual(set(tagger.CATEGORY_CRITERIA.keys()), expected)
        self.assertIn(tagger.DEFAULT_CATEGORY, expected)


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
            self.assertNotIn("star:", tweet_md)
            self.assertNotIn("priority:", tweet_md)
            self.assertNotIn("status:", tweet_md)
            self.assertNotIn("summary:", tweet_md)
            self.assertNotIn("**AI 摘要**", tweet_md)
            self.assertIn("你好，世界", tweet_md)
            self.assertIn("[查看原帖](https://x.com/tester/status/999001)", tweet_md)
            self.assertIn("<video src=", tweet_md)
            self.assertIn("> [!note]- 查看原文（英文）\n> Hello world", tweet_md)
            self.assertTrue(tweet_md.rstrip("\n").endswith("> [!note]- 查看原文（英文）\n> Hello world"))

            art_path = notes_dir / "2026-12-12 - A & B Test X Article.md"
            self.assertTrue(art_path.exists())
            art_md = art_path.read_text(encoding="utf-8")
            self.assertIn('title: "A & B: Test X Article"\n', art_md)
            self.assertIn("Article body paragraph one.\n\nArticle body paragraph two.", art_md)
            self.assertIn("read: false\n", art_md)
            self.assertNotIn("star:", art_md)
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
            # Unassigned/control Unicode chars (e.g. U+1FAEA rejected by macOS APFS with EILSEQ) must be stripped
            self.assertEqual(apply_mod.sanitize_filename("finally uncensored \U0001faea"), "finally uncensored")


class TestObsidianBasesNoPriorityDependency(unittest.TestCase):
    def test_clippings_bases_removed_priority_and_sort_by_published(self) -> None:
        import yaml

        base_files = [
            apply_mod.VAULT_ROOT / "Clippings" / "收藏库.base",
        ]
        missing = [str(bf) for bf in base_files if not bf.exists()]
        if missing:
            self.skipTest(f"Obsidian vault base file(s) not present locally: {', '.join(missing)}")

        for bf in base_files:
            raw = bf.read_text(encoding="utf-8")
            self.assertNotIn("priority", raw, f"{bf.name} still references priority")
            self.assertNotIn("note.star", raw, f"{bf.name} still references note.star")
            self.assertNotIn("star == true", raw, f"{bf.name} still filters by star == true")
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

    def test_strip_original_text_callout_idempotent_and_preserves_rest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Clippings"
            (root / "X").mkdir(parents=True)

            note = root / "X" / "2026-12-10 - translated.md"
            note.write_text(
                "---\n"
                'title: "Translated Note"\n'
                'url: "https://x.com/a/status/123"\n'
                "read: true\n"
                "star: true\n"
                "loom_img_enriched: true\n"
                "---\n\n"
                "# Translated Note\n\n"
                "> **作者**：Alice · **发布**：2026-12-10 · [查看原帖](https://x.com/a/status/123)\n\n"
                "这是中文译文正文，附带 [查看原文](https://example.com) 普通链接。\n\n"
                "![[Attachments/x/123/01.jpg]]\n\n"
                '<video src="https://video.twimg.com/v.mp4" controls></video>\n\n'
                "> [!note]- 查看原文（英文）\n"
                "> Original English paragraph 1.\n"
                ">\n"
                "> Original English paragraph 2.\n\n"
                "> [!abstract]- Loom 视觉解析（共 1 张干货图）\n"
                "> - **图 1（`01.jpg`）**：关键架构图解析。\n",
                encoding="utf-8",
            )

            res1 = migrator.migrate_directory(root, dry_run=False, samples=0)
            self.assertEqual(res1["per_dir"]["X"]["changed"], 1)
            self.assertEqual(res1["per_dir"]["X"]["removed_orig_callout"], 1)

            cleaned = note.read_text(encoding="utf-8")
            self.assertNotIn("> [!note]- 查看原文", cleaned)
            self.assertNotIn("Original English paragraph", cleaned)
            # Preserved fields & blocks
            self.assertIn("read: true\n", cleaned)
            self.assertIn("star: true\n", cleaned)
            self.assertIn("这是中文译文正文，附带 [查看原文](https://example.com) 普通链接。", cleaned)
            self.assertIn("![[Attachments/x/123/01.jpg]]", cleaned)
            self.assertIn('<video src="https://video.twimg.com/v.mp4" controls></video>', cleaned)
            self.assertIn("> [!abstract]- Loom 视觉解析（共 1 张干货图）", cleaned)
            self.assertIn("- **图 1（`01.jpg`）**：关键架构图解析。", cleaned)

            # Idempotency check
            res2 = migrator.migrate_directory(root, dry_run=False, samples=0)
            self.assertEqual(res2["per_dir"]["X"]["changed"], 0)
            self.assertEqual(res2["per_dir"]["X"]["removed_orig_callout"], 0)
            self.assertEqual(note.read_text(encoding="utf-8"), cleaned)

    def test_strip_visual_notes_idempotent_and_preserves_rest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Clippings"
            for sub in ("X", "Xiaohongshu", "Web", "Others"):
                (root / sub).mkdir(parents=True)

            note_x = root / "X" / "2026-12-10 - visual.md"
            note_x_orig = (
                "---\n"
                'title: "Visual Note"\n'
                'url: "https://x.com/a/status/456"\n'
                "published: 2026-12-10\n"
                "category: AI-前沿\n"
                "read: true\n"
                "star: true\n"
                "loom_img_enriched: true\n"
                "---\n\n"
                "# Visual Note\n\n"
                "> **作者**：Bob · **发布**：2026-12-10 · [查看原帖](https://x.com/a/status/456)\n\n"
                "这是中文译文正文，正文里提到 OCR 与视觉解析不应被误删。\n\n"
                "![[Attachments/x/456/01.webp]]\n\n"
                '<video src="https://video.twimg.com/v2.mp4" controls></video>\n\n'
                "> [!quote] 引用推文\n"
                "> Quoted content stays intact.\n\n"
                "> [!abstract]- Loom 视觉解析（共 2 张干货图）\n"
                "> - **图 1（`01.webp`）**：架构图解析。\n"
                "> - **图 2（`02.webp`）**：性能对比图。\n"
            )
            note_x.write_text(note_x_orig, encoding="utf-8")

            note_xhs = root / "Xiaohongshu" / "2026-12-11 - ocr.md"
            note_xhs.write_text(
                "---\r\n"
                'title: "OCR Note"\r\n'
                'url: "https://www.xiaohongshu.com/explore/abc"\r\n'
                "read: false\r\n"
                "star: false\r\n"
                "loom_img_enriched: true\r\n"
                "---\r\n\r\n"
                "正文第一段。\r\n\r\n"
                "> [!abstract]- 图片 OCR 文本\r\n"
                "> OCR line 1\r\n"
                "> OCR line 2\r\n\r\n"
                "正文第二段保留。\r\n\r\n"
                "> [!note]- 图片 OCR 文本\r\n"
                "> Legacy note OCR line\r\n",
                encoding="utf-8",
            )

            note_web = root / "Web" / "2026-12-12 - fm-only.md"
            note_web.write_text(
                "---\n"
                'title: "Enriched No Callout"\n'
                'url: "https://example.com/article"\n'
                "read: false\n"
                "star: false\n"
                "loom_img_enriched: true\n"
                "---\n\n"
                "普通网页剪藏正文。\n",
                encoding="utf-8",
            )

            note_others = root / "Others" / "2026-12-13 - clean.md"
            note_others_orig = (
                "---\n"
                'title: "Already Clean"\n'
                'url: "https://mp.weixin.qq.com/s/xyz"\n'
                "read: true\n"
                "star: false\n"
                "---\n\n"
                "无需修改的公众号笔记。\n"
            )
            note_others.write_text(note_others_orig, encoding="utf-8")

            # Default mode (strip_visual_notes=False) must NOT remove visual callouts or loom_img_enriched
            res_default = migrator.migrate_directory(root, dry_run=False, samples=0)
            self.assertEqual(res_default["per_dir"]["X"]["changed"], 0)
            self.assertEqual(res_default["per_dir"]["Xiaohongshu"]["changed"], 0)
            self.assertEqual(res_default["per_dir"]["Web"]["changed"], 0)
            self.assertEqual(note_x.read_text(encoding="utf-8"), note_x_orig)

            # Dry-run with strip_visual_notes=True reports hits without mutating files
            res_dry = migrator.migrate_directory(root, dry_run=True, samples=1, strip_visual_notes=True)
            self.assertEqual(res_dry["per_dir"]["X"]["changed"], 1)
            self.assertEqual(res_dry["per_dir"]["X"]["removed_visual_callout"], 1)
            self.assertEqual(res_dry["per_dir"]["X"]["removed_loom_img_enriched"], 1)
            self.assertEqual(res_dry["per_dir"]["Xiaohongshu"]["removed_visual_callout"], 1)
            self.assertEqual(res_dry["per_dir"]["Xiaohongshu"]["removed_loom_img_enriched"], 1)
            self.assertEqual(res_dry["per_dir"]["Web"]["removed_visual_callout"], 0)
            self.assertEqual(res_dry["per_dir"]["Web"]["removed_loom_img_enriched"], 1)
            self.assertEqual(res_dry["per_dir"]["Others"]["changed"], 0)
            self.assertEqual(note_x.read_text(encoding="utf-8"), note_x_orig)

            # Apply with strip_visual_notes=True
            res_apply = migrator.migrate_directory(root, dry_run=False, samples=0, strip_visual_notes=True)
            self.assertEqual(res_apply["per_dir"]["X"]["changed"], 1)
            self.assertEqual(res_apply["per_dir"]["Xiaohongshu"]["changed"], 1)
            self.assertEqual(res_apply["per_dir"]["Web"]["changed"], 1)
            self.assertEqual(res_apply["per_dir"]["Others"]["changed"], 0)

            x_after = note_x.read_text(encoding="utf-8")
            self.assertNotIn("Loom 视觉解析", x_after)
            self.assertNotIn("loom_img_enriched", x_after)
            self.assertNotIn("架构图解析", x_after)
            self.assertIn("read: true\n", x_after)
            self.assertIn("star: true\n", x_after)
            self.assertIn("category: AI-前沿\n", x_after)
            self.assertIn("published: 2026-12-10\n", x_after)
            self.assertIn('url: "https://x.com/a/status/456"\n', x_after)
            self.assertIn("这是中文译文正文，正文里提到 OCR 与视觉解析不应被误删。", x_after)
            self.assertIn("![[Attachments/x/456/01.webp]]", x_after)
            self.assertIn('<video src="https://video.twimg.com/v2.mp4" controls></video>', x_after)
            self.assertIn("> [!quote] 引用推文\n> Quoted content stays intact.", x_after)

            xhs_after_bytes = note_xhs.read_bytes()
            xhs_after = xhs_after_bytes.decode("utf-8")
            self.assertIn("\r\n", xhs_after)
            self.assertNotIn("图片 OCR 文本", xhs_after)
            self.assertNotIn("OCR line 1", xhs_after)
            self.assertNotIn("Legacy note OCR line", xhs_after)
            self.assertNotIn("loom_img_enriched", xhs_after)
            self.assertIn("正文第一段。\r\n\r\n正文第二段保留。\r\n", xhs_after)

            web_after = note_web.read_text(encoding="utf-8")
            self.assertNotIn("loom_img_enriched", web_after)
            self.assertIn("普通网页剪藏正文。\n", web_after)

            self.assertEqual(note_others.read_text(encoding="utf-8"), note_others_orig)

            # Second run must be 100% idempotent
            res_idem = migrator.migrate_directory(root, dry_run=False, samples=0, strip_visual_notes=True)
            for sub in ("X", "Xiaohongshu", "Web", "Others"):
                self.assertEqual(res_idem["per_dir"][sub]["changed"], 0)
                self.assertEqual(res_idem["per_dir"][sub]["removed_visual_callout"], 0)
                self.assertEqual(res_idem["per_dir"][sub]["removed_loom_img_enriched"], 0)
            self.assertEqual(note_x.read_text(encoding="utf-8"), x_after)
            self.assertEqual(note_xhs.read_bytes(), xhs_after_bytes)
            self.assertEqual(note_web.read_text(encoding="utf-8"), web_after)


class TestLoomEnrichImagesStarOnly(unittest.TestCase):
    def test_no_flash_lite_api_in_module(self) -> None:
        src = (SCRIPTS_DIR / "loom_enrich_images.py").read_text(encoding="utf-8")
        self.assertNotIn("generativelanguage.googleapis.com", src)
        self.assertNotIn("extract_visual_notes_flash", src)
        self.assertNotIn("VISION_MODEL", src)
        self.assertFalse(hasattr(enrich_mod, "extract_visual_notes_flash"))
        self.assertFalse(hasattr(enrich_mod, "gate_images_decision1"))

    def test_export_and_apply_star_folder_and_moved_attachment_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            star = vault / "Star"
            clip = vault / "Clippings" / "X"
            attach_101 = vault / "Attachments" / "x" / "101"
            attach_202 = vault / "Attachments" / "x" / "202"
            star.mkdir(parents=True)
            clip.mkdir(parents=True)
            attach_101.mkdir(parents=True)
            attach_202.mkdir(parents=True)

            img1 = attach_101 / "01.png"
            img2 = attach_101 / "02.png"
            other_01 = attach_202 / "01.png"
            tiny_badge = attach_101 / "badge.png"
            pix_big = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 120), False)
            pix_tiny = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 16, 16), False)
            img1.write_bytes(pix_big.tobytes("png"))
            img2.write_bytes(pix_big.tobytes("png"))
            other_01.write_bytes(pix_big.tobytes("png"))
            tiny_badge.write_bytes(pix_tiny.tobytes("png"))

            # Note in Clippings/ even with star: true must NOT be scanned or modified
            in_clippings = clip / "still_in_clippings.md"
            in_clippings.write_text(
                "---\n"
                'title: "Still In Clippings"\n'
                "read: false\n"
                "star: true\n"
                "---\n\n"
                "![[Attachments/x/101/01.png]]\n",
                encoding="utf-8",
            )

            # Note moved from Clippings/X/foo.md -> Star/foo.md with stale ../../Attachments/ relative path
            # and NO star: true frontmatter property
            moved_note = star / "moved_from_clippings.md"
            moved_note.write_text(
                "---\n"
                'title: "Starred Architecture"\n'
                "read: true\n"
                "---\n\n"
                "Body text.\n\n"
                "![](../../Attachments/x/101/01.png)\n"
                "![[../../Attachments/x/101/badge.png]]\n",
                encoding="utf-8",
            )

            # Plain note in Star/ without any frontmatter at all
            plain_star = star / "plain_star.md"
            plain_star.write_text(
                "# Plain Star Note\n\n"
                "![[Attachments/x/101/02.png]]\n",
                encoding="utf-8",
            )

            export_json = Path(tmp) / "pending.json"
            payload = enrich_mod.export_pending_json(export_json, star_root=star, vault_root=vault)
            self.assertEqual(payload["pending_count"], 2)
            self.assertEqual(payload["pending_images"], 2)
            exported_paths = {item["note_path"] for item in payload["pending"]}
            self.assertIn(str(moved_note), exported_paths)
            self.assertIn(str(plain_star), exported_paths)
            self.assertNotIn(str(in_clippings), exported_paths)

            # Verify ../../Attachments/x/101/01.png fell back to exact vault/Attachments/x/101/01.png
            # (not colliding with Attachments/x/202/01.png) and tiny badge was filtered out
            moved_entry = next(it for it in payload["pending"] if it["note_path"] == str(moved_note))
            self.assertEqual([im["path"] for im in moved_entry["images"]], [str(img1.resolve())])

            # Build Agent visual results JSON (including a Clippings/ note that must be rejected)
            apply_json = Path(tmp) / "results.json"
            apply_json.write_text(
                json.dumps(
                    [
                        {
                            "note_path": str(moved_note),
                            "visual_lines": ["- **图 1（`01.png`）**：Transformer Attention 架构图。"],
                            "kept_count": 1,
                        },
                        {
                            "note_path": str(plain_star),
                            "visual_lines": [],
                            "kept_count": 0,
                        },
                        {
                            "note_path": str(in_clippings),
                            "visual_lines": ["- **图 1**：should never be written"],
                            "kept_count": 1,
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            stats = enrich_mod.apply_enrichment_json(apply_json, vault_root=vault, sync_rag=False)
            self.assertEqual(stats["notes_updated"], 2)
            self.assertEqual(stats["notes_enriched_with_callout"], 1)
            self.assertEqual(stats["notes_marked_empty"], 1)
            self.assertEqual(stats["skipped_unpromoted"], 1)

            moved_txt = moved_note.read_text(encoding="utf-8")
            self.assertIn("loom_img_enriched: true\n", moved_txt)
            self.assertIn("> [!abstract]- Loom 视觉解析（共 1 张干货图）", moved_txt)
            self.assertIn("Transformer Attention 架构图", moved_txt)

            plain_txt = plain_star.read_text(encoding="utf-8")
            self.assertIn("loom_img_enriched: true\n", plain_txt)
            self.assertNotIn("Loom 视觉解析", plain_txt)

            clip_txt = in_clippings.read_text(encoding="utf-8")
            self.assertNotIn("loom_img_enriched", clip_txt)
            self.assertNotIn("should never be written", clip_txt)

            # Re-scanning should find 0 pending notes now
            after = enrich_mod.scan_pending_notes(star_root=star, vault_root=vault)
            self.assertEqual(after["pending_count"], 0)
            self.assertEqual(after["skipped_already"], 2)

    def test_resolve_image_path_blocks_vault_traversal_and_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            star = vault / "Star"
            attach = vault / "Attachments" / "x" / "101"
            star.mkdir(parents=True)
            attach.mkdir(parents=True)

            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 128, 128), False)
            inside_img = attach / "01.png"
            inside_img.write_bytes(pix.tobytes("png"))

            # Files outside vault that must NEVER be resolved
            outside_img = root / "outside.png"
            outside_img.write_bytes(pix.tobytes("png"))
            outside_att = root / "Attachments" / "x" / "101"
            outside_att.mkdir(parents=True)
            outside_same_rel = outside_att / "outside_only.png"
            outside_same_rel.write_bytes(pix.tobytes("png"))

            # Symlink inside vault pointing outside vault must also be rejected
            evil_symlink = attach / "escape.png"
            evil_symlink.symlink_to(outside_img)

            md_path = star / "moved.md"
            md_path.write_text("# test\n", encoding="utf-8")
            img_idx = enrich_mod.build_image_index(vault)

            # Valid moved-note fallback resolves to inside vault
            self.assertEqual(
                enrich_mod.resolve_image_path("../../Attachments/x/101/01.png", md_path, vault, img_idx),
                inside_img.resolve(),
            )
            # Moved-note relative path pointing to file ONLY outside vault is rejected
            self.assertIsNone(
                enrich_mod.resolve_image_path("../../Attachments/x/101/outside_only.png", md_path, vault, img_idx)
            )
            # Arbitrary ../ traversal outside vault is rejected
            self.assertIsNone(enrich_mod.resolve_image_path("../../outside.png", md_path, vault, img_idx))
            self.assertIsNone(
                enrich_mod.resolve_image_path("../../Attachments/../../outside.png", md_path, vault, img_idx)
            )
            # URL-encoded ../ traversal is rejected
            self.assertIsNone(enrich_mod.resolve_image_path("%2e%2e/%2e%2e/outside.png", md_path, vault, img_idx))
            # Absolute path outside (or even matching basename) is rejected
            self.assertIsNone(enrich_mod.resolve_image_path(str(outside_img), md_path, vault, img_idx))
            # Symlink escaping vault is rejected
            self.assertIsNone(enrich_mod.resolve_image_path("Attachments/x/101/escape.png", md_path, vault, img_idx))


class TestStarredVideoTranscription(unittest.TestCase):
    def test_only_star_folder_video_notes_trigger_transcribe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            star_dir = vault / "Star"
            x_dir = vault / "Clippings" / "X"
            star_dir.mkdir(parents=True)
            x_dir.mkdir(parents=True)

            clippings_vid = x_dir / "clippings_vid.md"
            clippings_vid.write_text(
                "---\n"
                'title: "Clippings Video"\n'
                "star: true\n"
                "has_video: true\n"
                "---\n\n"
                '<video src="https://video.twimg.com/clippings.mp4" controls></video>\n',
                encoding="utf-8",
            )

            # Note in Star/ without star: true frontmatter
            star_vid = star_dir / "star_vid.md"
            star_vid.write_text(
                "---\n"
                'title: "Starred Video"\n'
                "read: false\n"
                "has_video: true\n"
                "---\n\n"
                '<video src="https://video.twimg.com/starred.mp4" controls></video>\n',
                encoding="utf-8",
            )

            # Dry-run on Star/ picks up star_vid and never touches Clippings/X/
            dry = vid_mod.transcribe_starred_videos(root=star_dir, vault_root=vault, dry_run=True, sync_rag=False)
            self.assertEqual(dry["pending_count"], 1)
            self.assertEqual(dry["pending"][0]["note_path"], str(star_vid))

            fake_audio = Path(tmp) / "fake.m4a"
            fake_audio.write_bytes(b"fake-audio")

            import loom_ingest

            with (
                patch.object(vid_mod, "load_config", return_value={"gemini_api_key": "fake-key"}),
                patch.object(vid_mod, "download_video_audio", return_value=fake_audio) as mock_dl,
                patch.object(
                    loom_ingest,
                    "transcribe_audio_gemini",
                    return_value=("This is a transcribed talk about RLHF.", {"promptTokenCount": 100}),
                ) as mock_asr,
            ):
                res = vid_mod.transcribe_starred_videos(root=star_dir, vault_root=vault, dry_run=False, sync_rag=False)

            self.assertEqual(res["notes_transcribed"], 1)
            self.assertEqual(res["videos_transcribed"], 1)
            self.assertEqual(mock_dl.call_count, 1)
            self.assertEqual(mock_asr.call_count, 1)

            star_txt = star_vid.read_text(encoding="utf-8")
            self.assertIn("loom_video_transcribed: true\n", star_txt)
            self.assertIn("> [!abstract]- Loom 视频转录（gemini-transcribe-1 · 共 1 段）", star_txt)
            self.assertIn("This is a transcribed talk about RLHF.", star_txt)

            clip_txt = clippings_vid.read_text(encoding="utf-8")
            self.assertNotIn("loom_video_transcribed", clip_txt)
            self.assertNotIn("Loom 视频转录", clip_txt)

            # Second scan is idempotent
            after = vid_mod.scan_pending_video_notes(root=star_dir, vault_root=vault)
            self.assertEqual(after["pending_count"], 0)
            self.assertEqual(after["skipped_already"], 1)


class TestCleanClippingsPriorityAndXTitles(unittest.TestCase):
    def test_clean_priority_restore_titles_preserve_articles_and_update_wikilinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp)
            clippings = vault / "Clippings"
            x_dir = clippings / "X"
            xhs_dir = clippings / "Xiaohongshu"
            others_dir = clippings / "Others"
            wiki_dir = vault / "ai科研" / "Wiki"
            for d in (x_dir, xhs_dir, others_dir, wiki_dir):
                d.mkdir(parents=True)

            # 1. X-Article: must preserve original author title & filename, only strip priority
            art_file = x_dir / "2026-12-01 - Deep Dive into KV Cache & FlashAttention.md"
            art_file.write_text(
                "---\n"
                'title: "Deep Dive into KV Cache & FlashAttention"\n'
                "source: x-article\n"
                'author: "Researcher (@res)"\n'
                'tweet_id: "article_900001"\n'
                'url: "https://x.com/res/status/900001"\n'
                "published: 2026-12-01\n"
                "saved: 2026-12-02\n"
                'category: "AI与Agent"\n'
                "priority: 9.25\n"
                "read: true\n"
                "star: true\n"
                "---\n\n"
                "# Deep Dive into KV Cache & FlashAttention\n\n"
                "> **作者**：Researcher (@res) · **发布**：2026-12-01 · [查看原帖](https://x.com/res/status/900001)\n\n"
                "Full article body.\n",
                encoding="utf-8",
            )

            # 2. Host tweet linked to local X-Article: keeps linked article title & avoids collision with (90001)
            host_tweet = x_dir / "2026-12-01 - AI总结的KV缓存长文标题.md"
            host_tweet.write_text(
                "---\n"
                'title: "AI总结的KV缓存长文标题"\n'
                "source: x\n"
                'author: "Researcher (@res)"\n'
                'tweet_id: "20000000090001"\n'
                'url: "https://x.com/res/status/20000000090001"\n'
                "published: 2026-12-01\n"
                "saved: 2026-12-02\n"
                'category: "AI与Agent"\n'
                "priority: 8.50\n"
                "read: false\n"
                "star: false\n"
                'cover: "[[Attachments/x/article_900001/01.jpg]]"\n'
                "---\n\n"
                "# AI总结的KV缓存长文标题\n\n"
                "> **作者**：Researcher (@res) · **发布**：2026-12-01 · [查看原帖](https://x.com/res/status/20000000090001)\n\n"
                "https://x.com/i/article/900001\n\n"
                "> [!abstract] X 长文 · [[Clippings/X/2026-12-01 - Deep Dive into KV Cache & FlashAttention|中文翻译别名]]\n"
                "> ![[Attachments/x/article_900001/01.jpg]]\n",
                encoding="utf-8",
            )

            # 3. Foreign tweet with Chinese translation + `> [!note]- 查看原文` (including embedded 【引用】) + Loom 视觉解析
            en_tweet = x_dir / "2026-12-02 - AI总结的马斯克管Bot建议.md"
            en_tweet.write_text(
                "---\n"
                'title: "AI总结的马斯克管Bot建议"\n'
                "source: x\n"
                'author: "Elon Musk (@elonmusk)"\n'
                'tweet_id: "20000000012345"\n'
                'url: "https://x.com/elonmusk/status/20000000012345"\n'
                "published: 2026-12-02\n"
                "saved: 2026-12-03\n"
                'category: "AI与Agent"\n'
                "priority: 6.18\n"
                "read: true\n"
                "star: true\n"
                'cover: "[[Attachments/x/20000000012345/01.webp]]"\n'
                "---\n\n"
                "# AI总结的马斯克管Bot建议\n\n"
                "> **作者**：Elon Musk (@elonmusk) · **发布**：2026-12-02 · [查看原帖](https://x.com/elonmusk/status/20000000012345)\n\n"
                "给每个 Bot 分配一项具体职责，就像管理公司里的员工一样\n\n"
                "![[Attachments/x/20000000012345/01.webp]]\n\n"
                "> [!note]- 查看原文（英文）\n"
                "> Give each Bot a specific job, just like people in a company\n"
                ">\n"
                "> 【引用】引用推文 · Someone (@someone)\n"
                "> > Quoted text that must not pollute title.\n\n"
                "> [!abstract]- Loom 视觉解析（共 1 张干货图）\n"
                "> - **图 1**：组织架构图\n\n"
                "## 图片 OCR 文本\n"
                "Chief of Staff\n",
                encoding="utf-8",
            )

            # 4. Two Chinese tweets with identical truncated titles to test collision handling
            zh_tweet_1 = x_dir / "2026-12-03 - AI标题A.md"
            zh_tweet_1.write_text(
                "---\n"
                'title: "AI标题A"\n'
                "source: x\n"
                'author: "UserA (@a)"\n'
                'tweet_id: "30000000011111"\n'
                'url: "https://x.com/a/status/30000000011111"\n'
                "published: 2026-12-03\n"
                "saved: 2026-12-03\n"
                'category: "思考与成长"\n'
                "priority: 5.00\n"
                "read: false\n"
                "star: false\n"
                "---\n\n"
                "# AI标题A\n\n"
                "> **作者**：UserA (@a) · **发布**：2026-12-03 · [查看原帖](https://x.com/a/status/30000000011111)\n\n"
                "@someone https://t.co/abc 今天用 Qwen3.5 跑通了本地检索。\n",
                encoding="utf-8",
            )
            zh_tweet_2 = x_dir / "2026-12-03 - AI标题B.md"
            zh_tweet_2.write_text(
                "---\n"
                'title: "AI标题B"\n'
                "source: x\n"
                'author: "UserB (@b)"\n'
                'tweet_id: "30000000022222"\n'
                'url: "https://x.com/b/status/30000000022222"\n'
                "published: 2026-12-03\n"
                "saved: 2026-12-03\n"
                'category: "思考与成长"\n'
                "priority: 4.50\n"
                "read: false\n"
                "star: false\n"
                "---\n\n"
                "# AI标题B\n\n"
                "> **作者**：UserB (@b) · **发布**：2026-12-03 · [查看原帖](https://x.com/b/status/30000000022222)\n\n"
                "今天用 Qwen3.5 跑通了本地检索。\n",
                encoding="utf-8",
            )

            # 5. Non-X notes (Xiaohongshu & Others) must only lose `priority:`
            xhs_file = xhs_dir / "2026-12-01 - 小红书笔记.md"
            xhs_file.write_text(
                "---\n"
                'title: "小红书笔记"\n'
                "source: xiaohongshu\n"
                "priority: 7.20\n"
                "read: false\n"
                "star: true\n"
                "---\n\n# 小红书笔记\n\n正文。\n",
                encoding="utf-8",
            )
            other_file = others_dir / "2026-12-01 - 微信文章.md"
            other_file.write_text(
                "---\n"
                'title: "微信文章"\n'
                "source: wechat\n"
                "priority: 6.0\n"
                "read: true\n"
                "star: false\n"
                "---\n\n# 微信文章\n\n正文。\n",
                encoding="utf-8",
            )

            # 6. Wiki note linking to the renamed English tweet
            wiki_file = wiki_dir / "Guide.md"
            wiki_file.write_text(
                "参考：[[Clippings/X/2026-12-02 - AI总结的马斯克管Bot建议|马斯克建议]]\n"
                "以及短链：[[2026-12-02 - AI总结的马斯克管Bot建议#图片 OCR 文本]]\n",
                encoding="utf-8",
            )

            # Dry-run must not modify disk
            dry_stats = cleaner.run_migration(clippings_root=clippings, vault_root=vault, dry_run=True, sample=10)
            self.assertEqual(dry_stats["priority_removed"], 7)
            self.assertEqual(dry_stats["x_articles_preserved"], 1)
            self.assertEqual(dry_stats["x_files_renamed"], 4)
            self.assertEqual(dry_stats["wikilinks_updated"], 2)
            self.assertTrue(en_tweet.exists())
            self.assertIn("priority: 6.18", en_tweet.read_text(encoding="utf-8"))

            # Real run
            res1 = cleaner.run_migration(clippings_root=clippings, vault_root=vault, dry_run=False, sample=10)
            self.assertEqual(res1["priority_removed"], 7)
            self.assertEqual(res1["x_articles_preserved"], 1)
            self.assertEqual(res1["x_files_renamed"], 4)
            self.assertEqual(res1["wikilinks_updated"], 2)

            # Verify X-Article preserved filename & title, removed priority
            self.assertTrue(art_file.exists())
            art_txt = art_file.read_text(encoding="utf-8")
            self.assertNotIn("priority:", art_txt)
            self.assertIn('title: "Deep Dive into KV Cache & FlashAttention"', art_txt)
            self.assertIn("read: true\n", art_txt)
            self.assertIn("star: true\n", art_txt)

            # Verify host tweet kept article title and avoided collision via (90001)
            expected_host = x_dir / "2026-12-01 - Deep Dive into KV Cache & FlashAttention (90001).md"
            self.assertTrue(expected_host.exists())
            self.assertFalse(host_tweet.exists())
            self.assertIn('title: "Deep Dive into KV Cache & FlashAttention"', expected_host.read_text(encoding="utf-8"))

            # Verify foreign tweet used original English text, preserved translation/visual/OCR/cover/star/read
            expected_en = x_dir / "2026-12-02 - Give each Bot a specific job, just like people in a company.md"
            self.assertTrue(expected_en.exists())
            self.assertFalse(en_tweet.exists())
            en_txt = expected_en.read_text(encoding="utf-8")
            self.assertNotIn("priority:", en_txt)
            self.assertNotIn("status:", en_txt)
            self.assertNotIn("summary:", en_txt)
            self.assertIn('title: "Give each Bot a specific job, just like people in a company"', en_txt)
            self.assertIn("# Give each Bot a specific job, just like people in a company\n", en_txt)
            self.assertIn("给每个 Bot 分配一项具体职责", en_txt)
            self.assertIn("Loom 视觉解析", en_txt)
            self.assertIn("图片 OCR 文本", en_txt)
            self.assertIn('cover: "[[Attachments/x/20000000012345/01.webp]]"', en_txt)
            self.assertIn("read: true\n", en_txt)
            self.assertIn("star: true\n", en_txt)

            # Verify Chinese collision handling
            zh1_new = x_dir / "2026-12-03 - 今天用 Qwen3.5 跑通了本地检索.md"
            zh2_new = x_dir / "2026-12-03 - 今天用 Qwen3.5 跑通了本地检索 (22222).md"
            self.assertTrue(zh1_new.exists())
            self.assertTrue(zh2_new.exists())

            # Verify non-X notes stripped priority and kept other fields
            self.assertNotIn("priority:", xhs_file.read_text(encoding="utf-8"))
            self.assertIn("star: true\n", xhs_file.read_text(encoding="utf-8"))
            self.assertNotIn("priority:", other_file.read_text(encoding="utf-8"))
            self.assertIn("read: true\n", other_file.read_text(encoding="utf-8"))

            # Verify Wiki wikilinks updated cleanly
            wiki_txt = wiki_file.read_text(encoding="utf-8")
            self.assertIn(
                "[[Clippings/X/2026-12-02 - Give each Bot a specific job, just like people in a company|马斯克建议]]",
                wiki_txt,
            )
            self.assertIn(
                "[[2026-12-02 - Give each Bot a specific job, just like people in a company#图片 OCR 文本]]",
                wiki_txt,
            )

            # Idempotency check: second run must make 0 changes
            res2 = cleaner.run_migration(clippings_root=clippings, vault_root=vault, dry_run=False, sample=10)
            self.assertEqual(res2["priority_removed"], 0)
            self.assertEqual(res2["x_titles_updated"], 0)
            self.assertEqual(res2["x_files_renamed"], 0)
            self.assertEqual(res2["wikilinks_updated"], 0)


class TestClippingsDecisionTaggerDisabled(unittest.TestCase):
    def test_clippings_and_rescore_are_safe_noops_without_api_or_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clippings = Path(tmp) / "Clippings"
            (clippings / "Web").mkdir(parents=True)
            note = clippings / "Web" / "2026-12-10 - sample.md"
            original = "---\ntitle: Sample Web Note\n---\n\nBody text.\n"
            note.write_text(original, encoding="utf-8")

            with (
                patch.object(tagger, "CLIPPINGS_ROOT", clippings),
                patch.object(
                    tagger,
                    "classify_and_score_decision1",
                    side_effect=AssertionError("gemini-decision-1 must NOT be called"),
                ),
                patch.object(
                    tagger,
                    "generate_summary_and_meta",
                    side_effect=AssertionError("generate_summary_and_meta must NOT be called"),
                ),
                patch.object(
                    tagger,
                    "http_post_json",
                    side_effect=AssertionError("No HTTP requests may be sent"),
                ),
            ):
                res_clip = tagger.run_clippings_untagged("fake-key")
                res_all = tagger.run_rescore_all("fake-key")

            self.assertEqual(res_clip, {"processed": 0, "disabled": True})
            self.assertEqual(res_all, {"processed": 0, "disabled": True})
            self.assertEqual(note.read_text(encoding="utf-8"), original)

    def test_cli_clippings_and_rescore_exit_cleanly_without_api_key(self) -> None:
        for flag in ("--clippings", "--rescore-all"):
            buf = io.StringIO()
            with (
                patch.object(tagger, "load_config", return_value={}),
                patch.object(
                    tagger,
                    "http_post_json",
                    side_effect=AssertionError("No HTTP requests may be sent"),
                ),
                patch.object(sys, "argv", ["loom_decision_tagger.py", flag]),
                redirect_stdout(buf),
            ):
                tagger.main()
            output = buf.getvalue()
            self.assertIn("Disabled", output)
            self.assertIn("TAGGER_JSON:", output)


class TestImageEnrichmentWithoutDecision1(unittest.TestCase):
    @staticmethod
    def _write_png(path: Path, width: int, height: int) -> None:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
        path.write_bytes(pix.tobytes("png"))

    def test_filter_images_local_checks_existence_format_and_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_img = root / "diagram.png"
            tiny_img = root / "icon.png"
            empty_img = root / "empty.png"
            bad_img = root / "corrupt.jpg"
            wrong_ext = root / "doc.pdf"
            missing_img = root / "missing.png"

            self._write_png(good_img, 200, 120)
            self._write_png(tiny_img, 32, 32)
            empty_img.write_bytes(b"")
            bad_img.write_bytes(b"not-a-valid-image")
            wrong_ext.write_bytes(b"%PDF-1.4")

            imgs = [
                ("diagram.png", good_img),
                ("icon.png", tiny_img),
                ("empty.png", empty_img),
                ("corrupt.jpg", bad_img),
                ("doc.pdf", wrong_ext),
                ("missing.png", missing_img),
            ]
            kept = enrich_mod.filter_images_local(imgs, min_side=64)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0][1], good_img)
            self.assertFalse(hasattr(enrich_mod, "gate_images_decision1"))
            self.assertFalse(hasattr(enrich_mod, "extract_visual_notes_flash"))

    def test_cli_export_and_apply_work_without_api_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            star_dir = vault / "Star"
            attach = vault / "Attachments"
            star_dir.mkdir(parents=True)
            attach.mkdir(parents=True)

            good_img = attach / "arch.png"
            tiny_img = attach / "badge.png"
            self._write_png(good_img, 256, 128)
            self._write_png(tiny_img, 16, 16)

            note = star_dir / "2026-12-14 - visual.md"
            note.write_text(
                "---\ntitle: Visual Note\nread: false\n---\n\n![[arch.png]]\n![[badge.png]]\n",
                encoding="utf-8",
            )

            pending_json = Path(tmp) / "pending.json"
            results_json = Path(tmp) / "results.json"

            buf1 = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "loom_enrich_images.py",
                        "--vault",
                        str(vault),
                        "--export-pending",
                        str(pending_json),
                    ],
                ),
                redirect_stdout(buf1),
            ):
                enrich_mod.main()

            exported = json.loads(pending_json.read_text(encoding="utf-8"))
            self.assertEqual(exported["pending_count"], 1)
            self.assertEqual([im["filename"] for im in exported["pending"][0]["images"]], ["arch.png"])

            results_json.write_text(
                json.dumps(
                    [
                        {
                            "note_path": str(note),
                            "visual_lines": ["- **图 1（`arch.png`）**：核心架构图"],
                            "kept_count": 1,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            buf2 = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "loom_enrich_images.py",
                        "--vault",
                        str(vault),
                        "--apply-json",
                        str(results_json),
                        "--no-sync",
                    ],
                ),
                redirect_stdout(buf2),
            ):
                enrich_mod.main()

            updated = note.read_text(encoding="utf-8")
            self.assertIn("loom_img_enriched: true", updated)
            self.assertIn("> [!abstract]- Loom 视觉解析（共 1 张干货图）", updated)


if __name__ == "__main__":
    unittest.main()
