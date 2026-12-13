import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import loom_ingest as li  # noqa: E402


class TestTopicClassification(unittest.TestCase):
    def test_course_rules_separate_cs336_and_cme295(self) -> None:
        self.assertEqual(
            li.classify_topic(
                "Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 5: GPUs, TPUs",
                "",
                ["stanford-cs336", "deep-learning"],
                {},
            ),
            "stanford-cs336",
        )
        self.assertEqual(
            li.classify_topic(
                "Stanford CME295 Transformers & LLMs | Autumn 2026 | Lecture 3 - LLM training",
                "",
                ["stanford-cs336", "deep-learning"],
                {},
            ),
            "stanford-cme295",
        )
        self.assertEqual(
            li.classify_topic("Some URL", "", ["stanford-cs336"], {}, hint="cme295"),
            "stanford-cme295",
        )

    def test_bare_arxiv_id_routes_to_papers_and_unknown_falls_back_to_inbox(self) -> None:
        self.assertEqual(
            li.classify_topic("2604.00965v1", "", ["stanford-cs336"], {}),
            "papers",
        )
        self.assertEqual(
            li.classify_topic("Random Unrelated Topic", "No course here", ["stanford-cs336"], {}),
            "inbox",
        )

    def test_title_beats_leaked_hint_and_excerpt_and_underscore_cs336(self) -> None:
        # Title CME295 must beat CS336 mentioned in excerpt or leaked hint
        self.assertEqual(
            li.classify_topic(
                "Stanford CME295 Lecture 1",
                "Prerequisites: similar to Stanford CS336.",
                ["stanford-cs336"],
                {},
                hint="cs336",
            ),
            "stanford-cme295",
        )
        # Bare arXiv ID must beat leaked cs336 hint
        self.assertEqual(
            li.classify_topic("2604.00965v1", "Mentions cs336", ["stanford-cs336"], {}, hint="cs336"),
            "papers",
        )
        # Underscore filename cs336_assignment1_basics must match
        self.assertEqual(
            li.classify_topic("cs336_assignment1_basics", "", ["stanford-cs336"], {}),
            "stanford-cs336",
        )
        # Ambiguous excerpt mentioning both courses must not force either
        self.assertIsNone(
            li.infer_topic_rule("General Overview", "Compares Stanford CS336 and Stanford CME295.")
        )


class TestNamingNormalization(unittest.TestCase):
    def test_lecture_number_extraction_and_zero_padding(self) -> None:
        self.assertEqual(li.extract_lecture_number("Lecture 1: Overview"), 1)
        self.assertEqual(li.extract_lecture_number("Lec 03 - LLM training"), 3)
        self.assertEqual(li.extract_lecture_number("Stanford CME295 | Lecture 3 - LLM training"), 3)
        self.assertEqual(li.extract_lecture_number("第5讲：注意力机制"), 5)
        self.assertIsNone(li.extract_lecture_number("Ilya Sutskever NIPS 2014 Oral"))

    def test_build_video_filename_consistent_and_no_midword_cut(self) -> None:
        cs336_lec1 = li.build_video_filename(
            "youtube",
            "Stanford CS336 Language Modeling from Scratch | Spring 2026 | Lecture 1: Overview, Tokenization",
            "JuoVZkPBiKk",
        )
        self.assertEqual(cs336_lec1, "youtube-lec01-overview-tokenization-JuoVZkPBiKk.md")

        cme_lec3 = li.build_video_filename(
            "youtube",
            "Stanford CME295 Transformers & LLMs | Autumn 2026 | Lecture 3 - LLM training",
            "S3bCDcJhz4s",
        )
        self.assertEqual(cme_lec3, "youtube-lec03-llm-training-S3bCDcJhz4s.md")

        slug = li.slugify("stanford-cs336-language-modeling-from-scratch-spring-2026-lecture-5", max_len=60)
        self.assertFalse(slug.endswith("lectur"))
        self.assertFalse(slug.endswith("le"))

    def test_arxiv_pdf_detection_and_title_extraction(self) -> None:
        self.assertTrue(li.is_bare_arxiv_id("2604.00965v1"))
        self.assertTrue(li.is_bare_arxiv_id("2401.12345"))
        self.assertFalse(li.is_bare_arxiv_id("cs336_assignment1_basics"))

        short = li.extract_pdf_short_title(
            "",
            [(1, "A PREPRINT\nUNDERSTANDING TRANSFORMERS AND ATTENTION\nMECHANISMS\nMichel Fabrice")],
        )
        self.assertIsNotNone(short)
        self.assertTrue(short.startswith("understanding-transformers-and-attention"))

        # Garbage arXiv metadata must be ignored, and "3D ..." title must not be treated as affiliation
        short_3d = li.extract_pdf_short_title(
            "arXiv:2604.00965v1",
            [(1, "3D Vision Transformers for Robotics\n1Department of CS")],
        )
        self.assertEqual(short_3d, "3d-vision-transformers-for-robotics")

    def test_convert_new_pdfs_cleans_orphan_md_and_protects_existing_pdf(self) -> None:
        import pymupdf

        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp)
            papers_dir = raw_root / "papers"
            papers_dir.mkdir()

            pdf_path = papers_dir / "2604.00965v1.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((72, 72), "3D Vision Transformers for Robotics")
            doc.save(pdf_path)
            doc.close()

            orphan_md = papers_dir / "pdf-2604-00965v1.md"
            orphan_md.write_text("# old orphan", encoding="utf-8")

            manifest = {
                "pdfs": {
                    "papers/2604.00965v1.pdf": {
                        "mtime_ns": 0,
                        "size": 0,
                        "md_rel": "papers/pdf-2604-00965v1.md",
                    }
                },
                "videos": {},
                "webpages": {},
            }

            converted = li.convert_new_pdfs(raw_root, manifest, {}, force=True)
            self.assertEqual(len(converted), 1)
            self.assertFalse(orphan_md.exists())
            new_pdf = papers_dir / "2604.00965v1-3d-vision-transformers-for-robotics.pdf"
            new_md = papers_dir / "pdf-2604-00965v1-3d-vision-transformers-for-robotics.md"
            self.assertTrue(new_pdf.exists())
            self.assertTrue(new_md.exists())

            # Overwrite protection: another bare 2604.00965v1.pdf with same extracted title must NOT overwrite new_pdf
            pdf_dup = papers_dir / "2604.00965v1.pdf"
            doc2 = pymupdf.open()
            p2 = doc2.new_page()
            p2.insert_text((72, 72), "3D Vision Transformers for Robotics")
            doc2.save(pdf_dup)
            doc2.close()
            orig_size = new_pdf.stat().st_size

            li.convert_new_pdfs(raw_root, manifest, {}, force=True)
            self.assertTrue(pdf_dup.exists())
            self.assertEqual(new_pdf.stat().st_size, orig_size)


class TestUrlsCleanup(unittest.TestCase):
    def test_cleanup_removes_resolved_and_preserves_comments_and_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp)
            (raw_root / "stanford-cs336").mkdir()
            (raw_root / "stanford-cs336" / "v1.md").write_text("# v1", encoding="utf-8")
            (raw_root / "stanford-cs336" / "w1.md").write_text("# w1", encoding="utf-8")

            urls_txt = raw_root / "loom_urls.txt"
            urls_txt.write_text(
                "# Loom queue\n"
                "cs336\n"
                "https://www.youtube.com/watch?v=izZba4UA7iY\n"
                "https://cs336.stanford.edu/#coursework\n"
                "\n"
                "cme295\n"
                "https://www.youtube.com/watch?v=FAILED12345\n",
                encoding="utf-8",
            )

            manifest = {
                "pdfs": {},
                "videos": {"izZba4UA7iY": {"md_rel": "stanford-cs336/v1.md"}},
                "webpages": {"https://cs336.stanford.edu/": {"md_rel": "stanford-cs336/w1.md"}},
            }
            entries = li.load_urls_file(raw_root)
            resolved = li.collect_resolved_urls(entries, raw_root, manifest)
            res = li.cleanup_urls_file(raw_root, resolved)

            self.assertEqual(res["removed"], 2)
            self.assertEqual(res["kept"], ["https://www.youtube.com/watch?v=FAILED12345"])

            remaining = urls_txt.read_text(encoding="utf-8")
            self.assertIn("# Loom queue", remaining)
            self.assertNotIn("cs336\n", remaining)
            self.assertNotIn("izZba4UA7iY", remaining)
            self.assertNotIn("cs336.stanford.edu", remaining)
            self.assertIn("cme295\nhttps://www.youtube.com/watch?v=FAILED12345\n", remaining)
            # Ensure no leftover atomic temp files
            self.assertEqual(list(raw_root.glob(".loom_urls.*.tmp")), [])

    def test_load_urls_blank_line_resets_hint_and_strips_inline_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp)
            (raw_root / "loom_urls.txt").write_text(
                "\ufeffcs336\n"
                "https://cs336.stanford.edu/#coursework  # keep fragment, drop comment\n"
                "\n"
                "https://example.com/standalone\n",
                encoding="utf-8",
            )
            entries = li.load_urls_file(raw_root)
            self.assertEqual(
                entries,
                [
                    ("https://cs336.stanford.edu/#coursework", "cs336"),
                    ("https://example.com/standalone", None),
                ],
            )

    def test_failed_transcribe_and_bilibili_p2_not_deleted_and_group_comment_and_mode_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp)
            (raw_root / "stanford-cs336").mkdir()
            (raw_root / "talks").mkdir()
            (raw_root / "stanford-cs336" / "v1.md").write_text("# v1", encoding="utf-8")
            (raw_root / "talks" / "bili_p1.md").write_text("# p1", encoding="utf-8")

            urls_txt = raw_root / "loom_urls.txt"
            urls_txt.write_text(
                "cme295\n"
                "# pending retry\n"
                "https://www.youtube.com/watch?v=izZba4UA7iY\n"
                "https://www.bilibili.com/video/BV1sm826QEJa/?p=2\n",
                encoding="utf-8",
            )
            os.chmod(urls_txt, 0o644)

            manifest = {
                "pdfs": {},
                "videos": {
                    "izZba4UA7iY": {"md_rel": "stanford-cs336/v1.md"},
                    "BV1sm826QEJa": {"md_rel": "talks/bili_p1.md"},
                },
                "webpages": {},
            }
            entries = li.load_urls_file(raw_root)
            # Simulate --transcribe failure on izZba4UA7iY even though old manifest entry exists
            failed_urls = {"https://www.youtube.com/watch?v=izZba4UA7iY"}
            resolved = li.collect_resolved_urls(entries, raw_root, manifest, failed_urls=failed_urls)
            self.assertEqual(resolved, set())

            res = li.cleanup_urls_file(raw_root, resolved)
            self.assertEqual(res["removed"], 0)
            self.assertEqual(len(res["kept"]), 2)
            content = urls_txt.read_text(encoding="utf-8")
            self.assertIn("cme295\n# pending retry\n", content)
            self.assertEqual(stat.S_IMODE(urls_txt.stat().st_mode), 0o644)

            # Now simulate izZba4UA7iY resolved, BV1sm826QEJa?p=2 still not resolved -> mode stays 0644
            resolved2 = li.collect_resolved_urls(entries, raw_root, manifest)
            self.assertEqual(resolved2, {"https://www.youtube.com/watch?v=izZba4UA7iY"})
            res2 = li.cleanup_urls_file(raw_root, resolved2)
            self.assertEqual(res2["removed"], 1)
            self.assertEqual(res2["kept"], ["https://www.bilibili.com/video/BV1sm826QEJa/?p=2"])
            self.assertEqual(stat.S_IMODE(urls_txt.stat().st_mode), 0o644)


if __name__ == "__main__":
    unittest.main()
