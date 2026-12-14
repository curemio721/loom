import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

RAG_DIR = Path(__file__).resolve().parent.parent
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

import rag_engine  # noqa: E402
import server as rag_server  # noqa: E402
from rag_engine import ObsidianRAG, is_clipping_promoted, read_frontmatter  # noqa: E402


class TestPromotionRules(unittest.TestCase):
    def test_unpromoted_defaults_false(self) -> None:
        self.assertFalse(is_clipping_promoted({}))
        self.assertFalse(is_clipping_promoted({"title": "X Post", "source": "x"}))
        self.assertFalse(is_clipping_promoted({"loom_img_enriched": True, "tags": ["AI", "bloom"]}))

    def test_star_flag(self) -> None:
        self.assertTrue(is_clipping_promoted({"star": True}))
        self.assertTrue(is_clipping_promoted({"star": "true"}))
        self.assertFalse(is_clipping_promoted({"star": False}))
        self.assertFalse(is_clipping_promoted({"star": "false"}))
        # star: false is default checkbox; explicit loom_rag or loom tag still promotes for backward compat
        self.assertTrue(is_clipping_promoted({"star": False, "loom_rag": True}))
        self.assertTrue(is_clipping_promoted({"star": False, "tags": ["loom"]}))
        self.assertTrue(is_clipping_promoted({"loom": True}))
        self.assertTrue(is_clipping_promoted({"in_loom": True}))

    def test_loom_rag_flag(self) -> None:
        self.assertTrue(is_clipping_promoted({"loom_rag": True}))
        self.assertTrue(is_clipping_promoted({"loom_rag": "true"}))
        self.assertTrue(is_clipping_promoted({"loom_rag": "YES"}))
        self.assertTrue(is_clipping_promoted({"loom_rag": 1}))
        self.assertFalse(is_clipping_promoted({"loom_rag": False, "tags": ["loom"]}))
        self.assertFalse(is_clipping_promoted({"loom_rag": "false", "tags": ["loom"]}))

    def test_tags_promotion(self) -> None:
        self.assertTrue(is_clipping_promoted({"tags": ["loom"]}))
        self.assertTrue(is_clipping_promoted({"tags": ["ai", "loom/rag"]}))
        self.assertTrue(is_clipping_promoted({"tags": ["loom-rag"]}))
        self.assertTrue(is_clipping_promoted({"tags": ["#loom"]}))
        self.assertTrue(is_clipping_promoted({"tags": "research, loom"}))
        self.assertFalse(is_clipping_promoted({"tags": ["bloom", "loom_extra"]}))

    def test_read_frontmatter_handles_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "ok.md"
            p1.write_text("---\ntitle: Test\nloom_rag: true\ntags:\n  - loom\n---\n\n# Body\n", encoding="utf-8")
            self.assertEqual(read_frontmatter(p1).get("loom_rag"), True)

            p2 = Path(tmp) / "crlf.md"
            p2.write_text("---\r\ntags: [loom]\r\n---\r\n\r\nBody", encoding="utf-8")
            self.assertEqual(read_frontmatter(p2).get("tags"), ["loom"])

            p3 = Path(tmp) / "plain.md"
            p3.write_text("# No frontmatter\nJust text.", encoding="utf-8")
            self.assertEqual(read_frontmatter(p3), {})

            p4 = Path(tmp) / "bad_yaml.md"
            p4.write_text("---\n: [unclosed\n---\nBody", encoding="utf-8")
            self.assertEqual(read_frontmatter(p4), {})


class TestSyncAdmissionAndCleanup(unittest.TestCase):
    @staticmethod
    def _fake_encode_passages(texts: list[str]) -> list[np.ndarray]:
        vecs = []
        for i, _ in enumerate(texts):
            v = np.zeros(8, dtype=np.float32)
            v[i % 8] = 1.0
            vecs.append(v)
        return vecs

    @staticmethod
    def _fake_encode_query(query: str) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        v[0] = 1.0
        return v

    def _make_rag(self, scope_root: Path, raw_root: Path, db_path: Path) -> ObsidianRAG:
        fake_cfg = {
            "backend": "local",
            "gemini_api_key": "",
            "local_model": "BAAI/bge-small-zh-v1.5",
            "raw_root": str(raw_root),
        }
        with patch.object(rag_engine, "load_rag_config", return_value=fake_cfg):
            return ObsidianRAG(scope_root=scope_root, db_path=db_path)

    def test_sync_scans_star_folder_ignores_clippings_and_cleans_stale_docs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            star = root / "Star"
            clippings = root / "Clippings"
            raw = root / "Loom" / "raw"
            db_path = root / "index.db"

            star.mkdir(parents=True)
            (star / "AI").mkdir(parents=True)
            (clippings / "X").mkdir(parents=True)
            (clippings / "Others").mkdir(parents=True)
            (raw / "rl-alignment").mkdir(parents=True)
            (raw / "youtube_raw").mkdir(parents=True)

            # Clippings notes MUST be ignored even if they carry star: true / loom_rag: true / #loom
            clipping_starred = clippings / "X" / "2026-12-01 - starred in clippings.md"
            clipping_starred.write_text(
                "---\ntitle: Starred In Clippings\nsource: x\nstar: true\nloom_rag: true\ntags:\n  - loom\n---\n\nShould NOT be indexed.",
                encoding="utf-8",
            )
            clipping_plain = clippings / "Others" / "2026-12-02 - plain clipping.md"
            clipping_plain.write_text(
                "---\ntitle: Plain Clipping\nsource: web\n---\n\nAlso should NOT be indexed.",
                encoding="utf-8",
            )

            # Star/ notes MUST ALL be indexed regardless of frontmatter star/loom flags or tags
            star_plain = star / "2026-12-03 - deep dive.md"
            star_plain.write_text(
                "---\ntitle: RLHF Deep Dive\nsource: web\nread: false\n---\n\nDetailed derivation of PPO.",
                encoding="utf-8",
            )
            star_nested = star / "AI" / "2026-12-04 - curated thread.md"
            star_nested.write_text(
                "# Curated Systems Thread\n\nGPU memory hierarchy without frontmatter.",
                encoding="utf-8",
            )

            # Loom/raw/ notes (all indexed by default, except CATALOG.md & youtube_raw/)
            raw_pdf = raw / "rl-alignment" / "pdf-grpo-paper.md"
            raw_pdf.write_text(
                "---\ntitle: DeepSeekMath GRPO\nsource: pdf\n---\n\n## Page 1\nGroup Relative Policy Optimization.",
                encoding="utf-8",
            )
            (raw / "CATALOG.md").write_text("---\ntitle: Catalog\n---\n\nCatalog", encoding="utf-8")
            (raw / "youtube_raw" / "ignored.md").write_text("# Ignored", encoding="utf-8")

            rag = self._make_rag(star, raw, db_path)

            # Simulate pre-existing stale Clippings doc in index.db from before Star/ migration
            with rag._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO docs(rel_path, abs_path, subfolder, mtime_ns, file_size, title, source) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("X/2026-12-01 - starred in clippings.md", str(clipping_starred), "X", 1, 10, "Starred In Clippings", "x"),
                )
                stale_doc_id = cur.lastrowid
                vec = np.ones(8, dtype=np.float32) / np.sqrt(8.0)
                ccur = conn.execute(
                    "INSERT INTO chunks(doc_id, chunk_idx, text, display, embedding) VALUES (?, ?, ?, ?, ?)",
                    (stale_doc_id, 0, "Starred In Clippings RLHF", "Starred In Clippings RLHF", vec.tobytes()),
                )
                stale_cid = ccur.lastrowid
                conn.execute("INSERT INTO chunks_fts(rowid, tokens) VALUES (?, ?)", (stale_cid, "starred in clippings rlhf"))

            with patch.object(rag, "_encode_passages", side_effect=self._fake_encode_passages), \
                 patch.object(rag, "_encode_query", side_effect=self._fake_encode_query):
                res = rag.sync(force=False)
                self.assertEqual(res["total_docs"], 3)
                self.assertEqual(res["added"], 3)
                self.assertEqual(res["deleted"], 1)

                with rag._connect() as conn:
                    rels = {r[0] for r in conn.execute("SELECT rel_path FROM docs")}
                    self.assertEqual(
                        rels,
                        {
                            "Star/2026-12-03 - deep dive.md",
                            "Star/AI/2026-12-04 - curated thread.md",
                            "raw/rl-alignment/pdf-grpo-paper.md",
                        },
                    )
                    fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
                    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                    self.assertEqual(fts_count, chunk_count)

                # Search returns Star/ note and never returns Clippings/ note
                search_res = rag.search("RLHF", auto_sync=False)
                returned_rels = {r["rel_path"] for r in search_res["results"]}
                self.assertNotIn("X/2026-12-01 - starred in clippings.md", returned_rels)
                self.assertIn("Star/2026-12-03 - deep dive.md", returned_rels)

                # list_notes(subfolder="Star") and stats() reflect Star/ root
                star_notes = rag.list_notes(subfolder="Star")
                self.assertEqual(len(star_notes), 2)
                st = rag.stats()
                self.assertEqual(st["star_root"], str(star))
                self.assertEqual(st["clippings_root"], str(clippings))
                self.assertEqual(st["total_docs"], 3)

                # read_note supports Star/, Clippings/, raw/, and blocks traversal outside allowed roots
                r_star = rag.read_note("Star/2026-12-03 - deep dive.md")
                self.assertEqual(r_star["rel_path"], "Star/2026-12-03 - deep dive.md")
                self.assertIn("Detailed derivation of PPO.", r_star["content"])

                r_star_bare = rag.read_note("2026-12-03 - deep dive.md")
                self.assertEqual(r_star_bare["rel_path"], "Star/2026-12-03 - deep dive.md")

                r_clip = rag.read_note("Clippings/X/2026-12-01 - starred in clippings.md")
                self.assertEqual(r_clip["rel_path"], "Clippings/X/2026-12-01 - starred in clippings.md")
                self.assertIn("Should NOT be indexed.", r_clip["content"])

                r_clip_bare = rag.read_note("X/2026-12-01 - starred in clippings.md")
                self.assertEqual(r_clip_bare["rel_path"], "Clippings/X/2026-12-01 - starred in clippings.md")

                r_raw = rag.read_note("raw/rl-alignment/pdf-grpo-paper.md")
                self.assertEqual(r_raw["rel_path"], "raw/rl-alignment/pdf-grpo-paper.md")

                secret = root / "secret.md"
                secret.write_text("top secret", encoding="utf-8")
                r_denied_rel = rag.read_note("../secret.md")
                self.assertIn("Access denied", r_denied_rel.get("error", ""))
                r_denied_abs = rag.read_note(str(secret))
                self.assertIn("Access denied", r_denied_abs.get("error", ""))

                # Removing a note from Star/ -> incremental sync removes it cleanly
                star_plain.unlink()
                res2 = rag.sync(force=False)
                self.assertEqual(res2["total_docs"], 2)
                self.assertEqual(res2["deleted"], 1)
                with rag._connect() as conn:
                    rels2 = {r[0] for r in conn.execute("SELECT rel_path FROM docs")}
                    self.assertEqual(
                        rels2,
                        {
                            "Star/AI/2026-12-04 - curated thread.md",
                            "raw/rl-alignment/pdf-grpo-paper.md",
                        },
                    )
                    self.assertEqual(
                        conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
                        conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                    )


class TestDefaultRerankDisabled(unittest.TestCase):
    @staticmethod
    def _fake_encode_passages(texts: list[str]) -> list[np.ndarray]:
        vecs = []
        for i, _ in enumerate(texts):
            v = np.zeros(8, dtype=np.float32)
            v[i % 8] = 1.0
            vecs.append(v)
        return vecs

    @staticmethod
    def _fake_encode_query(query: str) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        v[0] = 1.0
        return v

    def test_search_and_mcp_tool_default_rerank_false_without_decision1(self) -> None:
        self.assertIs(inspect.signature(ObsidianRAG.search).parameters["rerank"].default, False)
        self.assertIs(inspect.signature(rag_server.search_vault).parameters["rerank"].default, False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scope = root / "Clippings"
            raw = root / "Loom" / "raw"
            db_path = root / "index.db"
            (raw / "papers").mkdir(parents=True)
            scope.mkdir(parents=True)

            (raw / "papers" / "doc1.md").write_text(
                "---\ntitle: RLHF Paper One\nsource: pdf\n---\n\nPPO and reward modeling.",
                encoding="utf-8",
            )
            (raw / "papers" / "doc2.md").write_text(
                "---\ntitle: RLHF Paper Two\nsource: pdf\n---\n\nGRPO and policy optimization.",
                encoding="utf-8",
            )

            fake_cfg = {
                "backend": "local",
                "gemini_api_key": "fake-api-key",
                "local_model": "BAAI/bge-small-zh-v1.5",
                "raw_root": str(raw),
            }
            with patch.object(rag_engine, "load_rag_config", return_value=fake_cfg):
                rag = ObsidianRAG(scope_root=scope, db_path=db_path)

            with (
                patch.object(rag, "_encode_passages", side_effect=self._fake_encode_passages),
                patch.object(rag, "_encode_query", side_effect=self._fake_encode_query),
                patch.object(
                    rag,
                    "_decision1_rerank",
                    side_effect=AssertionError("_decision1_rerank must NOT be called by default"),
                ),
            ):
                rag.sync(force=False)
                res = rag.search("RLHF", auto_sync=False)
                self.assertEqual(len(res["results"]), 2)
                self.assertEqual(res["rerank"], {"used": False})

                with patch.object(rag_server, "get_rag", return_value=rag):
                    mcp_res = json.loads(rag_server.search_vault(query="RLHF"))
                self.assertEqual(len(mcp_res["results"]), 2)
                self.assertEqual(mcp_res["rerank"], {"used": False})


if __name__ == "__main__":
    unittest.main()
