import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import backfill_x_clippings as backfill_mod  # noqa: E402
import x_likes_apply as apply_mod  # noqa: E402
import x_likes_fetch as fetch_mod  # noqa: E402
import x_markdown as xm  # noqa: E402


class TestXMarkdownRenderer(unittest.TestCase):
    def test_article_blocks_entities_styles_and_lists(self) -> None:
        content_state = {
            "blocks": [
                {"type": "header-one", "text": "一、安装", "inlineStyleRanges": [], "entityRanges": []},
                {
                    "type": "unstyled",
                    "text": "去 orca.dev/download 下载，或者关注 @Pluvio9yte。",
                    "inlineStyleRanges": [
                        {"offset": 0, "length": 1, "style": "Bold"},
                        {"offset": 28, "length": 11, "style": "Italic"},
                    ],
                    "entityRanges": [{"offset": 2, "length": 17, "key": 0}],
                },
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 1}]},
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 2}]},
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 3}]},
                {"type": "header-two", "text": "步骤", "inlineStyleRanges": [], "entityRanges": []},
                {"type": "ordered-list-item", "depth": 0, "text": "第一步", "inlineStyleRanges": [], "entityRanges": []},
                {"type": "ordered-list-item", "depth": 0, "text": "第二步", "inlineStyleRanges": [{"offset": 0, "length": 3, "style": "Bold"}], "entityRanges": []},
                {"type": "ordered-list-item", "depth": 1, "text": "子步骤", "inlineStyleRanges": [], "entityRanges": []},
                {"type": "ordered-list-item", "depth": 0, "text": "第三步", "inlineStyleRanges": [], "entityRanges": []},
                {"type": "unordered-list-item", "depth": 0, "text": "无序项 A", "inlineStyleRanges": [], "entityRanges": []},
                {"type": "unordered-list-item", "depth": 1, "text": "嵌套无序项", "inlineStyleRanges": [], "entityRanges": []},
                {"type": "blockquote", "text": "⚠️ 注意事项\n第二行引用", "inlineStyleRanges": [], "entityRanges": [{"offset": 0, "length": 2, "key": 4}]},
                {"type": "code-block", "text": "echo hello", "data": {"language": "sh"}},
                {"type": "code-block", "text": "echo world", "data": {"language": "sh"}},
                {
                    "type": "unstyled",
                    "text": "🔗：https://x.com/Pluvio9yte/status/2097627175193366621",
                    "inlineStyleRanges": [],
                    "entityRanges": [{"offset": 2, "length": 51, "key": 5}],
                },
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 6}]},
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 7}]},
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 8}]},
            ],
            "entityMap": [
                {"key": "0", "value": {"type": "LINK", "data": {"url": "https://orca.dev/download"}}},
                {
                    "key": "1",
                    "value": {
                        "type": "MARKDOWN",
                        "data": {"markdown": "```bash\n# Claude Code\nnpm i -g @anthropic-ai/claude-code\n```"},
                    },
                },
                {
                    "key": "2",
                    "value": {
                        "type": "MARKDOWN",
                        "data": {"markdown": "| 图标 | 意思 |\n| --- | --- |\n| 绿点 | 完成 |"},
                    },
                },
                {"key": "3", "value": {"type": "DIVIDER", "data": {}}},
                {"key": "4", "value": {"type": "TWEMOJI", "data": {"url": "https://abs.twimg.com/emoji/v2/svg/26a0.svg"}}},
                {"key": "5", "value": {"type": "LINK", "data": {"url": "https://x.com/Pluvio9yte/status/2097627175193366621"}}},
                {
                    "key": "6",
                    "value": {
                        "type": "MEDIA",
                        "data": {
                            "caption": "配图说明",
                            "mediaItems": [{"mediaId": "img1"}, {"mediaId": "img2"}],
                        },
                    },
                },
                {
                    "key": "7",
                    "value": {
                        "type": "MEDIA",
                        "data": {"mediaItems": [{"mediaId": "vid1"}]},
                    },
                },
                {"key": "8", "value": {"type": "TWEET", "data": {"tweetId": "123456"}}},
            ],
        }
        media_entities = [
            {
                "media_id": "img1",
                "media_info": {"__typename": "ApiImage", "original_img_url": "https://pbs.twimg.com/media/a.jpg"},
            },
            {
                "media_id": "img2",
                "media_info": {"__typename": "ApiImage", "original_img_url": "https://pbs.twimg.com/media/b.png"},
            },
            {
                "media_id": "vid1",
                "media_info": {
                    "__typename": "ApiVideo",
                    "preview_image": {"original_img_url": "https://pbs.twimg.com/thumb.jpg"},
                    "variants": [
                        {"bit_rate": 632000, "content_type": "video/mp4", "url": "https://video.twimg.com/low.mp4"},
                        {"bit_rate": 2176000, "content_type": "video/mp4", "url": "https://video.twimg.com/high.mp4"},
                    ],
                },
            },
        ]

        res = xm.render_article_content(
            content_state,
            media_entities,
            tweet_resolver=lambda tid: f"> [!quote] 嵌入推文\n> id={tid}",
        )
        md = res["markdown"]
        self.assertTrue(res["has_video"])
        self.assertIn("## 一、安装", md)
        self.assertIn("**去** [orca.dev/download](https://orca.dev/download) 下载，或者关注 *@Pluvio9yte*。", md)
        self.assertIn("```bash\n# Claude Code\nnpm i -g @anthropic-ai/claude-code\n```", md)
        self.assertIn("| 图标 | 意思 |\n| --- | --- |\n| 绿点 | 完成 |", md)
        self.assertIn("\n---\n", md)
        self.assertIn("### 步骤", md)
        self.assertIn("1. 第一步\n2. **第二步**\n   1. 子步骤\n3. 第三步", md)
        self.assertIn("- 无序项 A\n  - 嵌套无序项", md)
        self.assertIn("> ⚠️ 注意事项\n> 第二行引用", md)
        self.assertIn("```sh\necho hello\necho world\n```", md)
        # Bare URL matching anchor text should not be doubled into [url](url)
        self.assertIn("🔗：https://x.com/Pluvio9yte/status/2097627175193366621", md)
        self.assertNotIn("[https://x.com/Pluvio9yte/status/2097627175193366621]", md)
        self.assertIn("![image](https://pbs.twimg.com/media/a.jpg) ![image](https://pbs.twimg.com/media/b.png)\n*配图说明*", md)
        self.assertIn('<video src="https://video.twimg.com/high.mp4" poster="https://pbs.twimg.com/thumb.jpg"', md)
        self.assertIn("> [!quote] 嵌入推文\n> id=123456", md)

    def test_dict_entity_map_and_overlapping_styles(self) -> None:
        content_state = {
            "blocks": [
                {
                    "type": "unstyled",
                    "text": "bold and italic and code",
                    "inlineStyleRanges": [
                        {"offset": 0, "length": 15, "style": "Bold"},
                        {"offset": 9, "length": 6, "style": "Italic"},
                        {"offset": 20, "length": 4, "style": "Code"},
                    ],
                    "entityRanges": [],
                },
                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": "k0"}]},
            ],
            "entityMap": {
                "k0": {"value": {"type": "MARKDOWN", "data": {"markdown": "- parent\n  - child"}}}
            },
        }
        res = xm.render_article_content(content_state)
        self.assertIn("**bold and *italic*** and `code`", res["markdown"])
        self.assertIn("- parent\n  - child", res["markdown"])

    def test_note_tweet_utf16_richtext_html_unescape_and_tco_expansion(self) -> None:
        raw_text = "🚨This is &amp; bold &lt;tag&gt; https://t.co/abc123"
        # '🚨' takes 2 UTF-16 code units, so 'This is &amp; bold' starts at UTF-16 offset 2, length 18
        richtext = {"richtext_tags": [{"from_index": 2, "to_index": 20, "richtext_types": ["Bold"]}]}
        entities = {"urls": [{"url": "https://t.co/abc123", "expanded_url": "https://example.com/a?x=1&y=2"}]}
        out = xm.expand_and_unescape_tweet_text(raw_text, entities, richtext)
        self.assertEqual(out, "🚨**This is & bold** <tag> https://example.com/a?x=1&y=2")

    def test_overlapping_styles_across_whitespace_and_code_boundaries(self) -> None:
        # 1. Bold "a b" + Italic "b c" must not emit `**a *b**** c*`
        out1 = xm.apply_inline_markdown(
            "a b c",
            inline_styles=[
                {"offset": 0, "length": 3, "style": "Bold"},
                {"offset": 2, "length": 3, "style": "Italic"},
            ],
        )
        self.assertEqual(out1, "**a *b*** *c*")

        # 2. Bold "foo bar" + Code "bar baz" must not emit `**foo **`bar baz`
        out2 = xm.apply_inline_markdown(
            "foo bar baz",
            inline_styles=[
                {"offset": 0, "length": 7, "style": "Bold"},
                {"offset": 4, "length": 7, "style": "Code"},
            ],
        )
        self.assertEqual(out2, "**foo** `bar baz`")

        # 3. Leading/trailing spaces inside crossing spans
        out3 = xm.apply_inline_markdown(
            "foo bar baz",
            inline_styles=[
                {"offset": 0, "length": 8, "style": "Bold"},
                {"offset": 3, "length": 8, "style": "Italic"},
            ],
        )
        self.assertEqual(out3, "**foo *bar*** *baz*")

        # 4. Outer Bold ends at whitespace while Italic continues
        out4 = xm.apply_inline_markdown(
            "hello   world",
            inline_styles=[
                {"offset": 0, "length": 5, "style": "Bold"},
                {"offset": 0, "length": 13, "style": "Italic"},
            ],
        )
        self.assertEqual(out4, "***hello***   *world*")

        # 5. Intraword crossing without whitespace avoids broken `****`
        out5 = xm.apply_inline_markdown(
            "helloworld",
            inline_styles=[
                {"offset": 0, "length": 5, "style": "Bold"},
                {"offset": 3, "length": 5, "style": "Italic"},
            ],
        )
        self.assertEqual(out5, "**hel*lo***<em>wor</em>ld")

        # 6. Inline code containing backticks uses multi-backtick fence
        out6 = xm.apply_inline_markdown(
            "use `x` now",
            inline_styles=[{"offset": 0, "length": 11, "style": "Code"}],
        )
        self.assertEqual(out6, "``use `x` now``")

        out7 = xm.apply_inline_markdown(
            "`x`",
            inline_styles=[{"offset": 0, "length": 3, "style": "Code"}],
        )
        self.assertEqual(out7, "`` `x` ``")


class TestXFetchAndApplyIntegration(unittest.TestCase):
    def test_fetch_parse_tweet_node_enriches_article_and_note_richtext(self) -> None:
        raw_node = {
            "rest_id": "555001",
            "core": {"user_results": {"result": {"legacy": {"name": "Alice", "screen_name": "alice"}}}},
            "legacy": {"created_at": "Thu Dec 03 13:55:26 +0000 2026", "lang": "en", "entities": {}},
            "note_tweet": {
                "note_tweet_results": {
                    "result": {
                        "text": "🚀Launch &amp; Guide",
                        "richtext": {"richtext_tags": [{"from_index": 2, "to_index": 20, "richtext_types": ["Bold"]}]},
                        "entity_set": {"urls": []},
                    }
                }
            },
            "article": {
                "article_results": {
                    "result": {
                        "rest_id": "888001",
                        "title": "A &amp; B",
                        "preview_text": "Line1\nLine2",
                        "cover_media": {"media_info": {"original_img_url": "https://pbs.twimg.com/cover.jpg"}},
                    }
                }
            },
        }
        enriched_tw = {
            "article": {
                "article_results": {
                    "result": {
                        "rest_id": "888001",
                        "title": "A &amp; B",
                        "preview_text": "Line1\nLine2",
                        "cover_media": {"media_info": {"original_img_url": "https://pbs.twimg.com/cover.jpg"}},
                        "content_state": {
                            "blocks": [
                                {"type": "unstyled", "text": "Intro"},
                                {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 0}]},
                            ],
                            "entityMap": [
                                {"key": "0", "value": {"type": "MARKDOWN", "data": {"markdown": "```py\nprint(1)\n```"}}}
                            ],
                        },
                        "media_entities": [],
                    }
                }
            }
        }
        with patch.object(fetch_mod, "fetch_full_tweet_for_article", return_value=enriched_tw):
            parsed = fetch_mod.parse_tweet_node(raw_node, cookies={"auth_token": "x", "ct0": "y"}, registry={})
        self.assertEqual(parsed["text"], "🚀**Launch & Guide**")
        self.assertEqual(parsed["article"]["title"], "A & B")
        self.assertIn("```py\nprint(1)\n```", parsed["article"]["full_text"])

    def test_apply_writes_article_media_video_embedded_tweet_and_quoted_article(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            notes_dir = tmp_path / "Clippings" / "X"
            attach_dir = tmp_path / "Attachments" / "x"
            apply_mod._LOCAL_ARTICLE_CACHE.clear()
            apply_mod._FX_TWEET_CACHE.clear()

            tweet = {
                "tweet_id": "999100",
                "author": "Tester (@tester)",
                "url": "https://x.com/tester/status/999100",
                "published": "2026-12-13",
                "saved": "2026-12-14",
                "text": "https://x.com/i/article/777100",
                "lang": "zh",
                "images": [],
                "videos": [],
                "article": {
                    "article_id": "article_777100",
                    "title": "Code & Media Article",
                    "preview": "First preview line\nSecond preview line",
                    "cover_url": "https://pbs.twimg.com/media/cover.webp",
                    "content_state": {
                        "blocks": [
                            {"type": "unstyled", "text": "Body intro"},
                            {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 0}]},
                            {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 1}]},
                            {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 2}]},
                            {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 3}]},
                        ],
                        "entityMap": [
                            {"key": "0", "value": {"type": "MARKDOWN", "data": {"markdown": "```bash\nbrew install orca\n```"}}},
                            {"key": "1", "value": {"type": "MEDIA", "data": {"mediaItems": [{"mediaId": "m_img"}]}}},
                            {"key": "2", "value": {"type": "MEDIA", "data": {"mediaItems": [{"mediaId": "m_gif"}]}}},
                            {"key": "3", "value": {"type": "TWEET", "data": {"tweetId": "333001"}}},
                        ],
                    },
                    "media_entities": [
                        {
                            "media_id": "m_img",
                            "media_info": {"__typename": "ApiImage", "original_img_url": "https://pbs.twimg.com/media/inline.png"},
                        },
                        {
                            "media_id": "m_gif",
                            "media_info": {
                                "__typename": "ApiGif",
                                "preview_image": {"original_img_url": "https://pbs.twimg.com/gif_thumb.jpg"},
                                "variants": [{"bit_rate": 0, "content_type": "video/mp4", "url": "https://video.twimg.com/gif.mp4"}],
                            },
                        },
                    ],
                },
                "quote": {
                    "tweet_id": "999100",
                    "author": "Tester (@tester)",
                    "url": "https://x.com/tester/status/999100",
                    "text": "https://x.com/i/article/777100",
                    "images": [],
                    "videos": [],
                    "article": {
                        "article_id": "article_777100",
                        "title": "Code & Media Article",
                        "preview": "Quote line 1\nQuote line 2",
                    },
                },
            }
            ai = {"title": "代码与媒体长文", "category": "AI与Agent", "priority": 8.5}

            def fake_dl(url: str, dst: Path) -> bool:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"img")
                return True

            embedded_fx = {
                "url": "https://x.com/other/status/333001",
                "author": {"name": "Other", "screen_name": "other"},
                "text": "Embedded tweet content &amp; link",
                "media": {},
            }

            with (
                patch.object(apply_mod, "OUT_NOTES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ARTICLES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ATTACH_DIR", attach_dir),
                patch.object(apply_mod, "download_image", side_effect=fake_dl),
                patch.object(apply_mod, "fetch_fxtwitter_tweet", return_value=embedded_fx),
            ):
                out_path, synced_ids = apply_mod.write_tweet(tweet, ai)

            self.assertEqual(synced_ids, ["999100", "article_777100"])
            art_path = notes_dir / "2026-12-13 - Code & Media Article.md"
            self.assertTrue(art_path.exists())
            art_md = art_path.read_text(encoding="utf-8")
            self.assertIn("has_video: true\n", art_md)
            self.assertIn("read: false\n", art_md)
            self.assertIn("star: false\n", art_md)
            self.assertNotIn("status:", art_md)
            self.assertNotIn("summary:", art_md)
            self.assertIn("```bash\nbrew install orca\n```", art_md)
            self.assertIn("![[Attachments/x/article_777100/02.png]]", art_md)
            self.assertIn('<video src="https://video.twimg.com/gif.mp4"', art_md)
            self.assertIn("> [!quote] 引用推文 · Other (@other)\n> Embedded tweet content & link", art_md)

            tw_md = out_path.read_text(encoding="utf-8")
            # Multi-line preview inside callout must prefix every line with `> `
            self.assertIn("> First preview line\n> Second preview line\n>", tw_md)
            self.assertIn("> **长文**：[[Clippings/X/2026-12-13 - Code & Media Article|Code & Media Article]]", tw_md)
            self.assertIn("> Quote line 1\n> Quote line 2\n>", tw_md)

    def test_backfill_preserves_star_read_priority_and_loom_visual_callout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            notes_dir = tmp_path / "Clippings" / "X"
            attach_dir = tmp_path / "Attachments" / "x"
            notes_dir.mkdir(parents=True)
            apply_mod._LOCAL_ARTICLE_CACHE.clear()
            apply_mod._FX_TWEET_CACHE.clear()

            art_note = notes_dir / "2026-12-03 - Sample (Article).md"
            art_note.write_text(
                "---\n"
                'title: "Custom Kept Title"\n'
                "source: x-article\n"
                'author: "Author (@auth)"\n'
                'tweet_id: "article_111"\n'
                'url: "https://x.com/auth/status/222"\n'
                "published: 2026-12-03\n"
                "saved: 2026-12-08\n"
                'category: "AI与Agent"\n'
                "priority: 9.12\n"
                "read: true\n"
                "star: true\n"
                "has_video: false\n"
                'cover: "[[Attachments/x/article_111/01.webp]]"\n'
                "loom_img_enriched: true\n"
                "cssclasses:\n"
                "  - x-clipping\n"
                "tags:\n"
                "  - clippings/x-article\n"
                "---\n\n"
                "# Custom Kept Title\n\n"
                "> **作者**：Author (@auth) · **发布**：2026-12-03 · [查看原帖](https://x.com/auth/status/222)\n\n"
                "> [!quote]- 原推导语（点击展开）\n"
                "> https://x.com/i/article/111\n\n"
                "![[Attachments/x/article_111/01.webp]]\n\n"
                "Old incomplete body\n\n"
                "> [!abstract]- Loom 视觉解析（共 1 张干货图）\n"
                "> - **图 1（`01.webp`）**：保留干货解析。\n",
                encoding="utf-8",
            )

            fx_art = {
                "article_id": "article_111",
                "title": "Remote Title",
                "preview": "Remote preview",
                "cover_url": "https://pbs.twimg.com/media/cov.webp",
                "content_state": {
                    "blocks": [
                        {"type": "unstyled", "text": "Complete paragraph"},
                        {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 0}]},
                        {"type": "atomic", "text": " ", "entityRanges": [{"offset": 0, "length": 1, "key": 1}]},
                    ],
                    "entityMap": [
                        {"key": "0", "value": {"type": "MARKDOWN", "data": {"markdown": "```bash\necho ok\n```"}}},
                        {"key": "1", "value": {"type": "MEDIA", "data": {"mediaItems": [{"mediaId": "g1"}]}}},
                    ],
                },
                "media_entities": [
                    {
                        "media_id": "g1",
                        "media_info": {
                            "__typename": "ApiGif",
                            "preview_image": {"original_img_url": "https://pbs.twimg.com/g.jpg"},
                            "variants": [{"bit_rate": 0, "content_type": "video/mp4", "url": "https://video.twimg.com/g.mp4"}],
                        },
                    }
                ],
                "has_video": True,
                "full_text": "",
            }

            with (
                patch.object(apply_mod, "OUT_NOTES_DIR", notes_dir),
                patch.object(apply_mod, "OUT_ATTACH_DIR", attach_dir),
                patch.object(apply_mod, "fetch_fxtwitter_article", return_value=fx_art),
            ):
                res = backfill_mod.run_backfill(notes_dir, dry_run=False, workers=1)

            self.assertEqual(res["likes_articles_updated"], 1)
            updated = art_note.read_text(encoding="utf-8")
            self.assertIn('title: "Custom Kept Title"', updated)
            self.assertIn("priority: 9.12", updated)
            self.assertIn("read: true", updated)
            self.assertIn("star: true", updated)
            self.assertIn("has_video: true", updated)
            self.assertIn("loom_img_enriched: true", updated)
            self.assertNotIn("status:", updated)
            self.assertNotIn("summary:", updated)
            self.assertIn("```bash\necho ok\n```", updated)
            self.assertIn('<video src="https://video.twimg.com/g.mp4"', updated)
            self.assertIn("> [!abstract]- Loom 视觉解析（共 1 张干货图）", updated)

    def test_fetch_full_tweet_validates_content_state_blocks_before_returning(self) -> None:
        gql_empty_blocks = {
            "data": {
                "tweetResult": {
                    "result": {
                        "rest_id": "100",
                        "legacy": {"id_str": "100"},
                        "article": {
                            "article_results": {
                                "result": {
                                    "rest_id": "art_100",
                                    "title": "Partial",
                                    # Missing content_state.blocks
                                }
                            }
                        },
                    }
                }
            }
        }
        fx_payload = {
            "tweet": {
                "article": {
                    "id": "art_100",
                    "title": "Full Title",
                    "preview_text": "Preview",
                    "cover_media": {},
                    "content": {"blocks": [{"type": "unstyled", "text": "From fxtwitter"}], "entityMap": []},
                    "media_entities": [],
                }
            }
        }

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._data = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

        reg = {"TweetResultByRestId": {"url": "https://x.com/i/api/graphql/xxx/TweetResultByRestId", "features": {}}}
        with (
            patch.object(fetch_mod, "x_get", return_value=gql_empty_blocks),
            patch("urllib.request.urlopen", return_value=_FakeResp(fx_payload)) as mock_fx,
        ):
            res = fetch_mod.fetch_full_tweet_for_article(
                "100",
                "https://x.com/user/status/100",
                cookies={"auth_token": "a", "ct0": "b"},
                registry=reg,
            )
        self.assertIsNotNone(res)
        self.assertEqual(mock_fx.call_count, 1)
        blocks = res["article"]["article_results"]["result"]["content_state"]["blocks"]
        self.assertEqual(blocks[0]["text"], "From fxtwitter")

    def test_fetch_likes_dedups_synced_before_calling_parse_tweet_node(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            synced_path = tmp_path / "synced_ids.json"
            pending_path = tmp_path / "pending_tweets.json"
            ai_path = tmp_path / "pending_for_ai.json"

            synced_path.write_text(
                json.dumps({"111": {"synced_at": "2026-12-10T00:00:00Z", "source": "x_likes_sync"}}),
                encoding="utf-8",
            )

            def make_entry(tid: str) -> dict:
                return {
                    "content": {
                        "itemContent": {
                            "itemType": "TimelineTweet",
                            "tweet_results": {
                                "result": {
                                    "rest_id": tid,
                                    "core": {"user_results": {"result": {"legacy": {"name": "U", "screen_name": "u"}}}},
                                    "legacy": {"id_str": tid, "full_text": f"text {tid}", "created_at": "Thu Dec 03 13:55:26 +0000 2026", "lang": "en", "entities": {}},
                                    "article": {"article_results": {"result": {"rest_id": f"art_{tid}"}}},
                                }
                            },
                        }
                    }
                }

            likes_resp = {
                "data": {
                    "user": {
                        "result": {
                            "timeline": {
                                "timeline": {
                                    "instructions": [
                                        {
                                            "type": "TimelineAddEntries",
                                            # 111 is synced, 222 is new, 222 duplicate in same run
                                            "entries": [make_entry("111"), make_entry("222"), make_entry("222")],
                                        }
                                    ]
                                }
                            }
                        }
                    }
                }
            }

            parse_calls: list[str] = []
            orig_parse = fetch_mod.parse_tweet_node

            def spy_parse(tw: dict, **kwargs) -> dict:
                parse_calls.append(str(tw.get("rest_id")))
                return orig_parse(tw, **kwargs)

            with (
                patch.object(fetch_mod, "SYNCED_PATH", synced_path),
                patch.object(fetch_mod, "PENDING_PATH", pending_path),
                patch.object(fetch_mod, "PENDING_AI_INPUT_PATH", ai_path),
                patch.object(fetch_mod, "load_cookies", return_value={"auth_token": "a", "ct0": "b", "user_id": "99"}),
                patch.object(fetch_mod, "load_graphql_registry", return_value={"Likes": {"url": "https://x.com/i/api/graphql/y/Likes", "features": {}}}),
                patch.object(fetch_mod, "x_get", return_value=likes_resp),
                patch.object(fetch_mod, "parse_tweet_node", side_effect=spy_parse),
                patch.object(fetch_mod, "fetch_full_tweet_for_article", return_value=None) as mock_enrich,
            ):
                fetch_mod.fetch_likes(max_items=20, full_scan=False, stop_after_seen=10)

            self.assertEqual(parse_calls, ["222"])
            self.assertEqual(mock_enrich.call_count, 1)
            saved_pending = json.loads(pending_path.read_text(encoding="utf-8"))
            self.assertEqual([t["tweet_id"] for t in saved_pending], ["222"])


if __name__ == "__main__":
    unittest.main()
