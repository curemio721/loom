import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

LOOM_RAG_DIR = Path(__file__).resolve().parents[1]
BIN_PATH = LOOM_RAG_DIR / "bin" / "loom-rag"
if str(LOOM_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(LOOM_RAG_DIR))

import cli  # noqa: E402
import rag_engine  # noqa: E402


def _fake_vec(text: str, dim: int = 8):
    import numpy as np

    vec = np.zeros(dim, dtype=np.float32)
    low = text.lower()
    if "transformer" in low or "attention" in low:
        vec[0] = 1.0
    if "gradient" in low or "backprop" in low:
        vec[1] = 1.0
    if "python" in low or "cli" in low:
        vec[2] = 1.0
    if float(np.linalg.norm(vec)) == 0.0:
        vec[3] = 1.0
    return vec / np.linalg.norm(vec)


class TestCLILazyImports(unittest.TestCase):
    def _run_import_probe(self, argv: list[str], extra_env: dict[str, str] | None = None) -> set[str]:
        probe = (
            "import json, sys; "
            f"sys.path.insert(0, {str(LOOM_RAG_DIR)!r}); "
            "import cli; "
            "code = 0\n"
            "try:\n"
            f"    code = cli.main({argv!r})\n"
            "except SystemExit as exc:\n"
            "    code = int(exc.code or 0)\n"
            "loaded = [m for m in ('mcp', 'numpy', 'jieba', 'yaml', 'fastembed') if m in sys.modules]\n"
            "print('__PROBE__' + json.dumps({'code': code, 'loaded': loaded}))\n"
        )
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        marker = "__PROBE__"
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                payload = json.loads(line[len(marker):])
                self.assertEqual(payload["code"], 0, f"Unexpected exit code for {argv}: {proc.stdout}\n{proc.stderr}")
                return set(payload["loaded"])
        self.fail(f"Probe marker not found in stdout:\n{proc.stdout}\n{proc.stderr}")

    def test_help_and_read_do_not_load_heavy_deps(self):
        self.assertEqual(self._run_import_probe(["--help"]), set())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            star = root / "Star"
            star.mkdir()
            note = star / "sample.md"
            note.write_text("# Hello\n\nBody text.\n", encoding="utf-8")

            loaded = self._run_import_probe(
                ["read", "Star/sample.md", "--star-root", str(star), "--json"]
            )
            self.assertEqual(loaded, set())

    def test_stats_and_list_no_sync_do_not_load_heavy_deps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            star = root / "Star"
            raw = root / "raw"
            star.mkdir()
            raw.mkdir()
            db_path = root / "index.db"

            # Create an initialized empty DB
            rag_engine.ObsidianRAG(scope_root=star, db_path=db_path)

            loaded_stats = self._run_import_probe(
                ["stats", "--no-sync", "--db", str(db_path), "--star-root", str(star), "--raw-root", str(raw), "--json"]
            )
            self.assertEqual(loaded_stats, set())

            loaded_list = self._run_import_probe(
                ["list", "--no-sync", "--db", str(db_path), "--star-root", str(star), "--raw-root", str(raw), "--json"]
            )
            self.assertEqual(loaded_list, set())


class TestCLIEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.star_root = self.root / "Star"
        self.clippings_root = self.root / "Clippings"
        self.raw_root = self.root / "raw"
        self.db_path = self.root / "index.db"
        self.star_root.mkdir()
        self.clippings_root.mkdir()
        self.raw_root.mkdir()

        (self.star_root / "2026-12-10 - Attention Notes.md").write_text(
            "---\n"
            "title: Transformer Attention Deep Dive\n"
            "source: x\n"
            "category: AI科研\n"
            "published: 2026-12-10\n"
            "priority: 9\n"
            "status: unread\n"
            "has_video: false\n"
            "summary: Self-attention mechanism and scaling laws.\n"
            "---\n\n"
            "Transformer self-attention computes scaled dot-product attention across tokens.\n",
            encoding="utf-8",
        )
        (self.raw_root / "video-guide.md").write_text(
            "---\n"
            "title: Python CLI Patterns\n"
            "source: youtube\n"
            "category: AI开发与开源\n"
            "published: 2026-12-12\n"
            "priority: 6\n"
            "status: read\n"
            "has_video: true\n"
            "summary: Building fast Python CLIs with lazy imports.\n"
            "---\n\n"
            "Lazy imports keep Python CLI cold-start latency minimal.\n",
            encoding="utf-8",
        )
        (self.clippings_root / "clip-only.md").write_text(
            "# Clipping Note\n\nAccessible via read_note.\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def _base_flags(self) -> list[str]:
        return [
            "--db", str(self.db_path),
            "--star-root", str(self.star_root),
            "--clippings-root", str(self.clippings_root),
            "--raw-root", str(self.raw_root),
        ]

    def test_all_five_capabilities_text_and_json(self):
        with (
            mock.patch.object(
                rag_engine.ObsidianRAG,
                "_encode_passages",
                side_effect=lambda texts: [_fake_vec(t) for t in texts],
            ),
            mock.patch.object(
                rag_engine.ObsidianRAG,
                "_encode_query",
                side_effect=lambda q: _fake_vec(q),
            ),
            mock.patch.object(
                rag_engine.ObsidianRAG,
                "_decision1_rerank",
                side_effect=AssertionError("gemini-decision-1 must remain disabled by default"),
            ),
        ):
            # 1. sync (--json and text)
            code, out, err = self._run_cli(["sync", *self._base_flags(), "--json"])
            self.assertEqual(code, 0, err)
            sync_data = json.loads(out)
            self.assertEqual(sync_data["total_docs"], 2)
            self.assertEqual(sync_data["added"], 2)

            code, out, err = self._run_cli(["sync_index", "--force", *self._base_flags()])
            self.assertEqual(code, 0, err)
            self.assertIn("Sync complete", out)
            self.assertIn("Docs: 2", out)

            # 2. stats (--json and text)
            code, out, err = self._run_cli(["--json", "stats", "--no-sync", *self._base_flags()])
            self.assertEqual(code, 0, err)
            st = json.loads(out)
            self.assertEqual(st["total_docs"], 2)
            self.assertEqual(st["by_source"], {"youtube": 1, "x": 1})

            code, out, err = self._run_cli(["get_vault_stats", "--no-sync", *self._base_flags()])
            self.assertEqual(code, 0, err)
            self.assertIn("2 docs", out)

            # 3. list (filters, --json and text)
            code, out, err = self._run_cli(
                ["list", "--no-sync", "--has-video", "--source", "youtube", *self._base_flags(), "--json"]
            )
            self.assertEqual(code, 0, err)
            lst = json.loads(out)
            self.assertEqual(lst["count"], 1)
            self.assertEqual(lst["notes"][0]["rel_path"], "raw/video-guide.md")

            code, out, err = self._run_cli(
                ["list_notes", "--no-sync", "--sort-by", "priority", "--min-priority", "8", *self._base_flags()]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Transformer Attention Deep Dive", out)
            self.assertNotIn("Python CLI Patterns", out)

            # 4. search (--json and text, rerank default False)
            code, out, err = self._run_cli(
                ["search", "transformer attention", "--no-sync", "-k", "5", *self._base_flags(), "--json"]
            )
            self.assertEqual(code, 0, err)
            sdata = json.loads(out)
            self.assertEqual(sdata["rerank"], {"used": False})
            self.assertGreaterEqual(len(sdata["results"]), 1)
            self.assertEqual(sdata["results"][0]["title"], "Transformer Attention Deep Dive")

            code, out, err = self._run_cli(
                ["search_vault", "python cli", "--no-sync", *self._base_flags()]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Python CLI Patterns", out)

            # 5. read (Star/, Clippings/, raw/, text & --json)
            code, out, err = self._run_cli(["read", "Star/2026-12-10 - Attention Notes.md", *self._base_flags()])
            self.assertEqual(code, 0, err)
            self.assertIn("scaled dot-product attention", out)

            code, out, err = self._run_cli(
                ["read_note", "Clippings/clip-only.md", *self._base_flags(), "--json"]
            )
            self.assertEqual(code, 0, err)
            rdata = json.loads(out)
            self.assertEqual(rdata["rel_path"], "Clippings/clip-only.md")
            self.assertIn("Accessible via read_note", rdata["content"])

    def test_error_exit_codes(self):
        # Missing note -> exit 1
        code, out, err = self._run_cli(["read", "Star/does-not-exist.md", *self._base_flags()])
        self.assertEqual(code, 1)
        self.assertIn("Note not found", err)

        # Path traversal -> exit 1 + JSON error in --json mode
        code, out, err = self._run_cli(["read", "../../etc/passwd", *self._base_flags(), "--json"])
        self.assertEqual(code, 1)
        self.assertIn("Access denied", json.loads(out)["error"])

        # Missing DB with --no-sync -> exit 1
        code, out, err = self._run_cli(["stats", "--no-sync", *self._base_flags(), "--json"])
        self.assertEqual(code, 1)
        self.assertIn("not found", json.loads(out)["error"].lower())

    def test_bin_wrapper_subprocess(self):
        self.assertTrue(BIN_PATH.exists(), f"Wrapper missing: {BIN_PATH}")
        env = os.environ.copy()
        env["LOOM_RAG_PYTHON"] = sys.executable

        # Read note through actual bin/loom-rag wrapper
        proc = subprocess.run(
            [str(BIN_PATH), "read", "raw/video-guide.md", *self._base_flags()],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Lazy imports keep Python CLI", proc.stdout)

        # Missing note returns non-zero exit code
        proc_err = subprocess.run(
            [str(BIN_PATH), "read", "Star/missing.md", *self._base_flags()],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc_err.returncode, 1)
        self.assertIn("Error:", proc_err.stderr)


if __name__ == "__main__":
    unittest.main()
