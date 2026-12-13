import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import loom_decision_tagger as tagger  # noqa: E402
import migrate_clippings_frontmatter as migrator  # noqa: E402
import x_likes_apply as apply_mod  # noqa: E402


class TestDecisionTaggerClassifyOnly(unittest.TestCase):
    def test_x_classify_only_skips_summary_and_preserves_title_translation(self) -> None:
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
                        },
                        {
                            "id": "1002",
                            "author": "Bob (@bob)",
                            "article_title": "Original Article Title",
                            "text": "Long article body.",
                            "is_article": True,
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Pre-populated by Antigravity Agent
            out_path.write_text(
                json.dumps(
                    {
                        "1001": {
                            "title": "RLHF 与 PPO 深度解析",
                            "translation": "深入剖析 RLHF 与 PPO。",
                            "summary": "should not be kept",
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                patch.object(tagger, "X_PENDING_IN", in_path),
                patch.object(tagger, "X_PENDING_OUT", out_path),
                patch.object(
                    tagger,
                    "classify_and_score_decision1",
                    return_value=("AI科研", 8.5, 8.5, 120),
                ) as mock_d1,
                patch.object(
                    tagger,
                    "generate_summary_and_meta",
                    side_effect=AssertionError("generate_summary_and_meta must NOT be called in classify-only mode"),
                ),
            ):
                res = tagger.run_x_classify_only("fake-key", workers=2)

            self.assertEqual(res["processed"], 2)
            self.assertEqual(res["high_prio"], 2)
            self.assertEqual(mock_d1.call_count, 2)

            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["1001"]["title"], "RLHF 与 PPO 深度解析")
            self.assertEqual(saved["1001"]["translation"], "深入剖析 RLHF 与 PPO。")
            self.assertEqual(saved["1001"]["category"], "AI科研")
            self.assertEqual(saved["1001"]["priority"], 8.5)
            self.assertNotIn("summary", saved["1001"])

            self.assertEqual(saved["1002"]["title"], "Original Article Title")
            self.assertEqual(saved["1002"]["category"], "AI科研")
            self.assertEqual(saved["1002"]["priority"], 8.5)
            self.assertNotIn("summary", saved["1002"])


class TestXLikesApplySchema(unittest.TestCase):
    def test_write_tweet_and_article_new_frontmatter_and_clean_header(self) -> None:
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
                    "title": "Test X Article",
                    "full_text": "Article body paragraph.",
                    "preview": "Preview text",
                },
            }
            ai = {
                "title": "测试推文标题",
                "category": "AI与Agent",
                "priority": 8.25,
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
            self.assertIn("read: false\n", tweet_md)
            self.assertIn("star: false\n", tweet_md)
            self.assertNotIn("status:", tweet_md)
            self.assertNotIn("summary:", tweet_md)
            self.assertNotIn("**AI 摘要**", tweet_md)
            self.assertIn("你好，世界", tweet_md)
            self.assertIn("<video src=", tweet_md)
            self.assertIn("> [!note]- 查看原文（英文）", tweet_md)

            art_path = notes_dir / "2026-12-12 - Test X Article.md"
            self.assertTrue(art_path.exists())
            art_md = art_path.read_text(encoding="utf-8")
            self.assertIn("read: false\n", art_md)
            self.assertIn("star: false\n", art_md)
            self.assertNotIn("status:", art_md)
            self.assertNotIn("summary:", art_md)
            self.assertNotIn("**AI 摘要**", art_md)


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
