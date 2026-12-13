import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
