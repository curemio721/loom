#!/usr/bin/env python3
"""
Local Hybrid RAG Engine for Obsidian Star/ + iCloud Loom/raw/ (Read-Only on Vault).
- Vector search via Gemini Embedding 2 or local ONNX multilingual embeddings (fastembed + numpy)
- Keyword search via SQLite FTS5 + jieba Chinese/English tokenization
- Reciprocal Rank Fusion (RRF) + Frontmatter metadata filtering
- Incremental sync (auto-detects added, modified, and deleted notes)
"""
from __future__ import annotations

import os
import re
import json
import time
import sqlite3
import logging
import warnings
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Avoid stale local HuggingFace OAuth tokens breaking public model downloads
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
warnings.filterwarnings("ignore", category=SyntaxWarning)

_yaml_mod: Any = None
_jieba_mod: Any = None
_np_mod: Any = None


def _get_yaml() -> Any:
    global _yaml_mod
    if _yaml_mod is None:
        import yaml as _yaml
        _yaml_mod = _yaml
    return _yaml_mod


def _get_jieba() -> Any:
    global _jieba_mod
    if _jieba_mod is None:
        import jieba as _jieba
        # Silence jieba startup stdout logs so MCP stdio / CLI JSON is never polluted
        _jieba.setLogLevel(logging.WARNING)
        _jieba_mod = _jieba
    return _jieba_mod


def _get_numpy() -> Any:
    global _np_mod
    if _np_mod is None:
        import numpy as _np
        _np_mod = _np
    return _np_mod

DEFAULT_VAULT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
DEFAULT_STAR_ROOT = Path(
    os.environ.get(
        "LOOM_STAR_ROOT",
        os.environ.get(
            "LOOM_SCOPE_ROOT",
            os.environ.get("OBSIDIAN_RAG_ROOT", str(DEFAULT_VAULT / "Star")),
        ),
    )
)
DEFAULT_SCOPE = DEFAULT_STAR_ROOT
DEFAULT_CLIPPINGS_ROOT = Path(os.environ.get("LOOM_CLIPPINGS_ROOT", str(DEFAULT_VAULT / "Clippings")))
DEFAULT_RAW_ROOT = Path(
    os.environ.get(
        "LOOM_RAW_ROOT",
        os.environ.get(
            "OBSIDIAN_RAG_RAW_ROOT",
            str(Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/Loom/raw"),
        ),
    )
)
DEFAULT_CONFIG_PATH = Path(os.environ.get("LOOM_CONFIG", str(Path.home() / ".config/loom/config.json")))
LEGACY_CONFIG_PATH = Path.home() / ".config/obsidian-rag/config.json"
DEFAULT_DB = Path(os.environ.get("LOOM_DB", os.environ.get("OBSIDIAN_RAG_DB", str(Path.home() / ".cache/loom/index.db"))))
DEFAULT_MODEL_CACHE = Path(os.environ.get("LOOM_MODEL_CACHE", str(Path.home() / ".cache/loom/models")))
DEFAULT_MODEL = os.environ.get("LOOM_LOCAL_MODEL", "BAAI/bge-small-zh-v1.5")
DEFAULT_GEMINI_MODEL = os.environ.get("LOOM_GEMINI_MODEL", "gemini-embedding-2-preview")
DEFAULT_GEMINI_DIM = int(os.environ.get("LOOM_GEMINI_DIM", "1536"))


def load_rag_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "backend": "auto",
        "gemini_api_key": "",
        "gemini_model": DEFAULT_GEMINI_MODEL,
        "gemini_dim": DEFAULT_GEMINI_DIM,
        "local_model": DEFAULT_MODEL,
        "raw_root": str(DEFAULT_RAW_ROOT),
    }
    cfg_file = DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else LEGACY_CONFIG_PATH
    if cfg_file.exists():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update({k: v for k, v in loaded.items() if v is not None})
        except Exception:
            pass
    if os.environ.get("GEMINI_API_KEY") and not cfg.get("gemini_api_key"):
        cfg["gemini_api_key"] = os.environ["GEMINI_API_KEY"]
    return cfg

CHUNK_MAX_CHARS = 650
CHUNK_OVERLAP = 80
RRF_K = 60


def tokenize_for_fts(text: str) -> str:
    """Segment Chinese with jieba search mode while preserving English/numeric tokens."""
    if not text:
        return ""
    jieba = _get_jieba()
    tokens = []
    for tok in jieba.cut_for_search(text):
        t = tok.strip().lower()
        if t and not re.fullmatch(r"[\W_]+", t):
            tokens.append(t)
    return " ".join(tokens)


def read_frontmatter(fp: Path) -> dict[str, Any]:
    """Read only the YAML frontmatter block from a markdown file without loading the full body."""
    try:
        with fp.open("r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
            if first_line not in ("---\n", "---\r\n"):
                return {}
            fm_lines: list[str] = []
            for line in f:
                if line in ("---\n", "---\r\n", "---"):
                    try:
                        loaded = _get_yaml().safe_load("".join(fm_lines))
                        return loaded if isinstance(loaded, dict) else {}
                    except Exception:
                        return {}
                fm_lines.append(line)
    except OSError:
        return {}
    return {}


def _parse_bool_flag(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("true", "yes", "1", "on"):
            return True
        if norm in ("false", "no", "0", "off", ""):
            return False
    return None


def is_clipping_promoted(meta: dict[str, Any]) -> bool:
    """
    Determine whether an Obsidian Clippings/ note is promoted into Loom RAG.
    - Primary switch: `star: true` promotes the note.
    - Backward-compatible explicit flags: `loom_rag`, `loom`, `in_loom` (`loom_rag: false` opts out even if tagged).
    - Otherwise, `tags` containing `loom`, `loom/*` (nested tag), or `loom-rag` promotes the note.
    """
    if "star" in meta and meta["star"] is not None:
        if _parse_bool_flag(meta["star"]) is True:
            return True

    for key in ("loom_rag", "loom", "in_loom"):
        if key in meta and meta[key] is not None:
            parsed = _parse_bool_flag(meta[key])
            if parsed is not None:
                return parsed

    tags_val = meta.get("tags")
    if not tags_val:
        return False

    if isinstance(tags_val, list):
        raw_tags = [str(t) for t in tags_val if t is not None]
    elif isinstance(tags_val, str):
        raw_tags = [t for t in re.split(r"[,\s]+", tags_val) if t]
    else:
        raw_tags = [str(tags_val)]

    for tag in raw_tags:
        norm_tag = tag.strip().lstrip("#").lower()
        if norm_tag in ("loom", "loom-rag") or norm_tag.startswith("loom/"):
            return True
    return False


def parse_markdown_note(fp: Path, scope_root: Path, rel_prefix: str = "") -> dict[str, Any]:
    raw = fp.read_text(encoding="utf-8", errors="ignore")
    meta: dict[str, Any] = {}
    body = raw

    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            fm_text = raw[4:end_idx]
            body = raw[end_idx + 4:].lstrip("\r\n")
            try:
                loaded = _get_yaml().safe_load(fm_text)
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}

    rel_path = rel_prefix + fp.relative_to(scope_root).as_posix()
    subfolder = rel_path.split("/", 1)[0] if "/" in rel_path else ""

    title = str(meta.get("title") or fp.stem).strip()
    source = str(meta.get("source") or subfolder.lower() or "unknown").strip()
    author = str(meta.get("author") or "").strip()
    url = str(meta.get("url") or "").strip()
    published = str(meta.get("published") or "")[:10]
    category = str(meta.get("category") or "").strip()
    summary = str(meta.get("summary") or "").strip()
    if "status" in meta and meta["status"] is not None:
        status = str(meta["status"]).strip()
    elif "read" in meta and meta["read"] is not None:
        status = "read" if _parse_bool_flag(meta["read"]) else "unread"
    else:
        status = "unread"
    cover = str(meta.get("cover") or "").strip()

    raw_prio = meta.get("priority", 0)
    try:
        priority = round(float(raw_prio), 2)
    except Exception:
        priority = 0.0

    has_video = bool(meta.get("has_video", False))
    tags_val = meta.get("tags") or []
    if isinstance(tags_val, list):
        tags = ", ".join(str(t) for t in tags_val)
    else:
        tags = str(tags_val)

    # Extract local media attachments referenced in body
    attachments = re.findall(r"!\[\[([^\]|#]+)", body)

    return {
        "rel_path": rel_path,
        "abs_path": str(fp),
        "subfolder": subfolder,
        "title": title,
        "source": source,
        "author": author,
        "url": url,
        "published": published,
        "category": category,
        "summary": summary,
        "priority": priority,
        "status": status,
        "has_video": 1 if has_video else 0,
        "cover": cover,
        "tags": tags,
        "attachments": json.dumps(attachments[:12], ensure_ascii=False),
        "body": body,
    }


def chunk_note(
    doc: dict[str, Any],
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split markdown body into semantic chunks with title/summary context header."""
    header_parts = [f"标题: {doc['title']}"]
    if doc["category"]:
        header_parts.append(f"分类: {doc['category']}")
    if doc["summary"]:
        header_parts.append(f"摘要: {doc['summary']}")
    ctx_prefix = " | ".join(header_parts)

    # Clean up raw HTML video tags & embed wikilinks for cleaner text indexing
    body = doc["body"]
    body = re.sub(r"<video[^>]*>.*?</video>", "", body, flags=re.S | re.I)
    body = re.sub(r"!\[\[[^\]]+\]\]", "", body)
    # Strip leading H1 & author/summary blockquote if duplicated
    lines = body.splitlines()
    cleaned_lines = []
    for line in lines:
        if line.startswith("> **作者**：") or line.startswith("> **AI 摘要**："):
            continue
        cleaned_lines.append(line)
    body = "\n".join(cleaned_lines).strip()

    # Split into paragraphs while keeping markdown headings attached
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    if not paragraphs:
        return [{"chunk_idx": 0, "text": ctx_prefix, "display": doc["summary"] or doc["title"]}]

    chunks: list[dict[str, Any]] = []
    cur = ""
    for para in paragraphs:
        if len(para) > max_chars:
            # Flush current buffer first
            if cur:
                chunks.append({"text": f"{ctx_prefix}\n\n{cur}", "display": cur})
                cur = ""
            # Hard-split oversized paragraph with overlap
            start = 0
            while start < len(para):
                piece = para[start:start + max_chars].strip()
                if piece:
                    chunks.append({"text": f"{ctx_prefix}\n\n{piece}", "display": piece})
                start += max_chars - overlap
            continue

        if cur and len(cur) + len(para) + 2 > max_chars:
            chunks.append({"text": f"{ctx_prefix}\n\n{cur}", "display": cur})
            tail = cur[-overlap:] if len(cur) > overlap else cur
            cur = f"{tail}\n\n{para}" if len(tail) + len(para) < max_chars else para
        else:
            cur = f"{cur}\n\n{para}" if cur else para

    if cur:
        chunks.append({"text": f"{ctx_prefix}\n\n{cur}", "display": cur})

    for idx, c in enumerate(chunks):
        c["chunk_idx"] = idx
    return chunks


class ObsidianRAG:
    def __init__(
        self,
        scope_root: Path = DEFAULT_SCOPE,
        db_path: Path = DEFAULT_DB,
        model_name: str | None = None,
        clippings_root: Path | None = None,
        read_only: bool = False,
    ):
        cfg = load_rag_config()
        self.scope_root = Path(scope_root)
        self.star_root = self.scope_root
        if clippings_root is not None:
            self.clippings_root = Path(clippings_root)
        elif self.scope_root.name == "Star" or (self.scope_root.parent / "Clippings").exists():
            self.clippings_root = self.scope_root.parent / "Clippings"
        else:
            self.clippings_root = DEFAULT_CLIPPINGS_ROOT
        self.raw_root = Path(str(cfg.get("raw_root") or DEFAULT_RAW_ROOT)).expanduser()
        self.db_path = Path(db_path)
        self.read_only = bool(read_only)
        self.gemini_api_key = str(cfg.get("gemini_api_key") or "").strip()
        self.gemini_model = str(cfg.get("gemini_model") or DEFAULT_GEMINI_MODEL).strip()
        self.gemini_dim = int(cfg.get("gemini_dim") or DEFAULT_GEMINI_DIM)
        req_backend = str(cfg.get("backend") or "auto").lower()

        if (req_backend == "gemini" or (req_backend == "auto" and self.gemini_api_key)) and self.gemini_api_key:
            self.backend = "gemini"
            self.chunk_max_chars = 2400
            self.chunk_overlap = 200
            self.model_name = model_name or f"gemini:{self.gemini_model}:{self.gemini_dim}:c2400"
        else:
            self.backend = "local"
            self.chunk_max_chars = CHUNK_MAX_CHARS
            self.chunk_overlap = CHUNK_OVERLAP
            self.model_name = model_name or str(cfg.get("local_model") or DEFAULT_MODEL)

        self._embedder: Any = None
        if not self.read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from fastembed import TextEmbedding
            DEFAULT_MODEL_CACHE.mkdir(parents=True, exist_ok=True)
            # Use local_files_only if model already cached to guarantee 0 network calls on MCP startup
            has_cached = any(DEFAULT_MODEL_CACHE.rglob("*.onnx"))
            try:
                self._embedder = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(DEFAULT_MODEL_CACHE),
                    local_files_only=has_cached,
                )
            except Exception:
                self._embedder = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(DEFAULT_MODEL_CACHE),
                )
        return self._embedder

    def _is_e5_model(self) -> bool:
        return "e5" in self.model_name.lower()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            if not self.db_path.exists():
                raise FileNotFoundError(f"Index database not found: {self.db_path}")
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=30)
            conn.row_factory = sqlite3.Row
            return conn
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta_info (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );

                CREATE TABLE IF NOT EXISTS docs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rel_path TEXT UNIQUE NOT NULL,
                    abs_path TEXT NOT NULL,
                    subfolder TEXT,
                    mtime_ns INTEGER NOT NULL,
                    file_size INTEGER NOT NULL,
                    title TEXT,
                    source TEXT,
                    author TEXT,
                    url TEXT,
                    published TEXT,
                    category TEXT,
                    summary TEXT,
                    priority INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'unread',
                    has_video INTEGER DEFAULT 0,
                    cover TEXT,
                    tags TEXT,
                    attachments TEXT
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    display TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_docs_source ON docs(source);
                CREATE INDEX IF NOT EXISTS idx_docs_category ON docs(category);
                CREATE INDEX IF NOT EXISTS idx_docs_priority ON docs(priority);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    tokens,
                    tokenize='unicode61'
                );
                """
            )
            # Check if model changed -> wipe index so dimensions match
            row = conn.execute("SELECT value FROM meta_info WHERE key='model_name'").fetchone()
            if row and row["value"] != self.model_name:
                conn.executescript(
                    """
                    DELETE FROM chunks;
                    DELETE FROM docs;
                    DELETE FROM chunks_fts;
                    """
                )
            conn.execute(
                "INSERT OR REPLACE INTO meta_info(key, value) VALUES('model_name', ?)",
                (self.model_name,),
            )

    def _gemini_embed_batch(self, texts: list[str], task_type: str) -> list[Any]:
        """Call Gemini REST batchEmbedContents with exponential backoff for Free Tier friendliness."""
        np = _get_numpy()
        out: list[Any] = []
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:batchEmbedContents?key={self.gemini_api_key}"
        )
        batch_limit = 50
        for i in range(0, len(texts), batch_limit):
            chunk = texts[i : i + batch_limit]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.gemini_model}",
                        "content": {"parts": [{"text": t}]},
                        "taskType": task_type,
                        "outputDimensionality": self.gemini_dim,
                    }
                    for t in chunk
                ]
            }
            body = json.dumps(payload).encode("utf-8")
            last_err: Exception | None = None
            for attempt in range(8):
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    for emb in data.get("embeddings", []):
                        arr = np.asarray(emb["values"], dtype=np.float32)
                        norm = np.linalg.norm(arr)
                        if norm > 0:
                            arr = arr / norm
                        out.append(arr)
                    last_err = None
                    if len(texts) > batch_limit:
                        time.sleep(0.15)
                    break
                except urllib.error.HTTPError as e:
                    last_err = e
                    err_txt = e.read().decode("utf-8", errors="ignore")
                    if e.code in (429, 500, 503):
                        if "per day" in err_txt.lower() or "free_tier_requests" in err_txt.lower():
                            raise RuntimeError(f"Gemini daily quota reached: {err_txt[:300]}")
                        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_txt)
                        wait_s = float(m.group(1)) + 2.0 if m else min(65, 4 * (attempt + 1))
                        if wait_s > 90:
                            raise RuntimeError(f"Gemini rate limit requires long wait ({wait_s}s): {err_txt[:200]}")
                        time.sleep(wait_s)
                        continue
                    raise
                except Exception as e:
                    last_err = e
                    time.sleep(min(30, 2 ** attempt))
            if last_err is not None:
                raise last_err
        return out

    def _encode_passages(self, texts: list[str]) -> list[Any]:
        if not texts:
            return []
        if self.backend == "gemini":
            return self._gemini_embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")
        np = _get_numpy()
        inputs = [f"passage: {t}" for t in texts] if self._is_e5_model() else texts
        vecs = list(self.embedder.embed(inputs))
        out = []
        for v in vecs:
            arr = np.asarray(v, dtype=np.float32)
            norm = np.linalg.norm(arr)
            if norm > 0:
                arr = arr / norm
            out.append(arr)
        return out

    def _encode_query(self, query: str) -> Any:
        if self.backend == "gemini":
            return self._gemini_embed_batch([query], task_type="RETRIEVAL_QUERY")[0]
        np = _get_numpy()
        inp = f"query: {query}" if self._is_e5_model() else query
        v = next(self.embedder.embed([inp]))
        arr = np.asarray(v, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr

    def sync(self, force: bool = False, batch_size: int = 32) -> dict[str, Any]:
        """Incrementally sync Loom raw_root/ and Obsidian Star/ into local SQLite index (strictly read-only on Vault)."""
        t0 = time.time()

        # 1. Scan current .md files across Obsidian Star/ (all notes admitted) and Loom raw_root/
        current_files: dict[str, tuple[Path, Path, str, int, int]] = {}
        scan_roots: list[tuple[Path, str]] = []
        if self.scope_root.exists():
            scan_roots.append((self.scope_root, "Star/"))
        if self.raw_root.exists():
            scan_roots.append((self.raw_root, "raw/"))

        if not scan_roots:
            return {"error": f"Neither Star root ({self.scope_root}) nor raw root ({self.raw_root}) exists"}

        for scan_root, prefix in scan_roots:
            for root, dirs, files in os.walk(scan_root):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "youtube_raw"]
                for f in files:
                    if f.startswith(".") or not f.endswith(".md"):
                        continue
                    if prefix == "raw/" and f == "CATALOG.md":
                        continue
                    fp = Path(root) / f
                    st = fp.stat()
                    rel = prefix + fp.relative_to(scan_root).as_posix()
                    current_files[rel] = (fp, scan_root, prefix, st.st_mtime_ns, st.st_size)

        with self._connect() as conn:
            if force:
                conn.executescript("DELETE FROM chunks; DELETE FROM docs; DELETE FROM chunks_fts;")

            existing = {
                row["rel_path"]: (row["id"], row["mtime_ns"], row["file_size"])
                for row in conn.execute("SELECT id, rel_path, mtime_ns, file_size FROM docs")
            }

            # 2. Remove deleted notes
            deleted_rels = [r for r in existing if r not in current_files]
            if deleted_rels:
                for rel in deleted_rels:
                    doc_id = existing[rel][0]
                    chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
                    for cid in chunk_ids:
                        conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
                    conn.execute("DELETE FROM docs WHERE id=?", (doc_id,))

            # 3. Identify added or modified notes
            to_index: list[tuple[str, Path, Path, str, int, int, int | None]] = []
            for rel, (fp, scan_root, prefix, mtime_ns, fsize) in current_files.items():
                if rel not in existing:
                    to_index.append((rel, fp, scan_root, prefix, mtime_ns, fsize, None))
                else:
                    doc_id, old_mtime, old_size = existing[rel]
                    if old_mtime != mtime_ns or old_size != fsize:
                        to_index.append((rel, fp, scan_root, prefix, mtime_ns, fsize, doc_id))

            # 4. Parse, chunk, and embed in batches
            added_cnt = 0
            updated_cnt = 0
            total_new_chunks = 0

            for start in range(0, len(to_index), batch_size):
                batch = to_index[start:start + batch_size]
                parsed_batch = []
                all_chunk_texts = []
                chunk_slices = []

                for rel, fp, scan_root, prefix, mtime_ns, fsize, old_doc_id in batch:
                    doc = parse_markdown_note(fp, scan_root, prefix)
                    chunks = chunk_note(doc, max_chars=self.chunk_max_chars, overlap=self.chunk_overlap)
                    s_idx = len(all_chunk_texts)
                    for c in chunks:
                        all_chunk_texts.append(c["text"])
                    e_idx = len(all_chunk_texts)
                    parsed_batch.append((rel, mtime_ns, fsize, old_doc_id, doc, chunks))
                    chunk_slices.append((s_idx, e_idx))

                vectors = self._encode_passages(all_chunk_texts)

                for (rel, mtime_ns, fsize, old_doc_id, doc, chunks), (s_idx, e_idx) in zip(parsed_batch, chunk_slices):
                    if old_doc_id is not None:
                        old_cids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE doc_id=?", (old_doc_id,))]
                        for cid in old_cids:
                            conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
                        conn.execute("DELETE FROM docs WHERE id=?", (old_doc_id,))
                        updated_cnt += 1
                    else:
                        added_cnt += 1

                    cur = conn.execute(
                        """
                        INSERT INTO docs(
                            rel_path, abs_path, subfolder, mtime_ns, file_size,
                            title, source, author, url, published, category,
                            summary, priority, status, has_video, cover, tags, attachments
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc["rel_path"], doc["abs_path"], doc["subfolder"], mtime_ns, fsize,
                            doc["title"], doc["source"], doc["author"], doc["url"], doc["published"],
                            doc["category"], doc["summary"], doc["priority"], doc["status"],
                            doc["has_video"], doc["cover"], doc["tags"], doc["attachments"],
                        ),
                    )
                    doc_id = cur.lastrowid

                    for c, vec in zip(chunks, vectors[s_idx:e_idx]):
                        ccur = conn.execute(
                            "INSERT INTO chunks(doc_id, chunk_idx, text, display, embedding) VALUES (?, ?, ?, ?, ?)",
                            (doc_id, c["chunk_idx"], c["text"], c["display"], vec.tobytes()),
                        )
                        cid = ccur.lastrowid
                        fts_tokens = tokenize_for_fts(c["text"])
                        conn.execute("INSERT INTO chunks_fts(rowid, tokens) VALUES (?, ?)", (cid, fts_tokens))
                        total_new_chunks += 1

                conn.commit()

            total_docs = conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            conn.execute(
                "INSERT OR REPLACE INTO meta_info(key, value) VALUES('last_sync', ?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"),),
            )

        return {
            "backend": self.backend,
            "model": self.model_name,
            "total_docs": total_docs,
            "total_chunks": total_chunks,
            "added": added_cnt,
            "updated": updated_cnt,
            "deleted": len(deleted_rels),
            "new_chunks_embedded": total_new_chunks,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    def _decision1_rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        reading_goal: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Rerank retrieved candidates by reading priority using gemini-decision-1 (Decisions API)."""
        if not self.gemini_api_key or len(candidates) <= 1:
            return candidates, {"used": False}

        t0 = time.time()
        goal_line = f"Reading goal: {reading_goal}\n" if reading_goal else ""
        ctx_parts = [f"User query: {query}\n{goal_line}\nCandidates to prioritize:\n"]
        questions: dict[str, Any] = {}
        tier_criteria = {
            "read_first": (
                "High-density practical guide, foundational deep-dive, primary paper/lecture, "
                "or directly actionable workflow the user should read FIRST for this query."
            ),
            "read_later": (
                "Useful supplementary perspective, secondary case study, or advanced detail "
                "worth reading AFTER the top picks."
            ),
            "skip_or_skim": (
                "Brief news announcement, event teaser, low-density remark, tangential mention, "
                "or redundant item that can be skimmed or skipped."
            ),
        }

        for idx, item in enumerate(candidates, 1):
            summary_txt = (item.get("summary") or "").strip()
            snippet_txt = (item.get("snippet") or "").strip()[:360]
            ctx_parts.append(
                f"[Item {idx}] Title: {item.get('title', '')} | Source: {item.get('source', '')} | "
                f"Date: {item.get('published', '')} | StoredPriority: {item.get('priority', 0)}\n"
                f"Summary: {summary_txt}\nExcerpt: {snippet_txt}\n"
            )
            questions[f"tier_{idx}"] = {
                "type": "choice",
                "instructions": f"Classify Item {idx}'s reading priority for the user query and goal.",
                "criteria": tier_criteria,
            }
            questions[f"rel_{idx}"] = {
                "type": "noul",
                "instructions": f"Is Item {idx} highly relevant, substantive, and high-value for the user query?",
            }

        payload = {
            "model": "gemini-decision-1",
            "input": "\n".join(ctx_parts),
            "questions": questions,
        }
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/decisions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.gemini_api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return candidates, {"used": False, "error": str(e)[:160]}

        answers = data.get("answers", {})
        usage = data.get("usage", {})
        tier_rank_map = {"read_first": 3, "read_later": 2, "skip_or_skim": 1}
        tier_label_map = {
            "read_first": "① 优先精读",
            "read_later": "② 进阶参考",
            "skip_or_skim": "③ 速览/可略",
        }

        enriched: list[tuple[tuple[int, float, float], dict[str, Any]]] = []
        tier_counts = {"read_first": 0, "read_later": 0, "skip_or_skim": 0}
        for idx, item in enumerate(candidates, 1):
            t_ans = answers.get(f"tier_{idx}", {})
            r_ans = answers.get(f"rel_{idx}", {})
            tier = str(t_ans.get("choice") or "read_later")
            if tier not in tier_rank_map:
                tier = "read_later"
            tier_counts[tier] += 1
            rel_prob = float(r_ans.get("noul", 0.5))
            tier_conf = float(t_ans.get("confidence", 0.5))
            out_item = dict(item)
            out_item["reading_tier"] = tier
            out_item["reading_tier_label"] = tier_label_map[tier]
            out_item["decision_score"] = round(rel_prob, 4)
            out_item["tier_confidence"] = round(tier_conf, 4)
            # Sort by tier rank, then calibrated relevance probability, then original RRF score
            sort_key = (tier_rank_map[tier], rel_prob, float(item.get("score", 0.0)))
            enriched.append((sort_key, out_item))

        enriched.sort(key=lambda x: x[0], reverse=True)
        in_tok = int(usage.get("total_input_tokens", 0))
        meta = {
            "used": True,
            "model": "gemini-decision-1",
            "candidates_evaluated": len(candidates),
            "tier_counts": tier_counts,
            "input_tokens": in_tok,
            "est_cost_usd": round((in_tok / 1e6) * 0.10, 6),
            "elapsed_ms": round((time.time() - t0) * 1000),
        }
        return [x[1] for x in enriched], meta

    def search(
        self,
        query: str,
        top_k: int = 8,
        source: str | None = None,
        category: str | None = None,
        subfolder: str | None = None,
        min_priority: int | None = None,
        status: str | None = None,
        has_video: bool | None = None,
        date_from: str | None = None,
        auto_sync: bool = True,
        rerank: bool = False,
        reading_goal: str | None = None,
    ) -> dict[str, Any]:
        if auto_sync and not self.read_only:
            self.sync(force=False)

        where_clauses = []
        params: list[Any] = []
        if source:
            where_clauses.append("d.source = ?")
            params.append(source)
        if category:
            where_clauses.append("d.category = ?")
            params.append(category)
        if subfolder:
            where_clauses.append("LOWER(d.subfolder) = LOWER(?)")
            params.append(subfolder)
        if min_priority is not None:
            where_clauses.append("d.priority >= ?")
            params.append(float(min_priority))
        if status:
            where_clauses.append("d.status = ?")
            params.append(status)
        if has_video is not None:
            where_clauses.append("d.has_video = ?")
            params.append(1 if has_video else 0)
        if date_from:
            where_clauses.append("d.published >= ?")
            params.append(date_from)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT c.id AS chunk_id, c.doc_id, c.display, c.embedding,
                       d.rel_path, d.abs_path, d.title, d.source, d.author, d.url,
                       d.published, d.category, d.summary, d.priority, d.status,
                       d.has_video, d.cover, d.attachments
                FROM chunks c
                JOIN docs d ON c.doc_id = d.id
                {where_sql}
                """,
                params,
            ).fetchall()

            if not rows:
                return {"query": query, "results": [], "total_candidates": 0}

            # 1. Vector similarity ranking
            np = _get_numpy()
            q_vec = self._encode_query(query)
            mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            sims = mat @ q_vec  # cosine similarity since both normalized
            vec_order = np.argsort(-sims)
            vec_rank = {rows[int(i)]["chunk_id"]: rank + 1 for rank, i in enumerate(vec_order[:200])}
            vec_score_map = {rows[int(i)]["chunk_id"]: float(sims[int(i)]) for i in vec_order[:200]}

            # 2. FTS5 keyword ranking
            fts_rank: dict[int, int] = {}
            q_tokens = [t for t in tokenize_for_fts(query).split() if len(t) >= 1]
            if q_tokens:
                fts_expr = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in q_tokens[:12])
                allowed_cids = {r["chunk_id"] for r in rows}
                try:
                    fts_rows = conn.execute(
                        "SELECT rowid, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT 200",
                        (fts_expr,),
                    ).fetchall()
                    r_idx = 0
                    for fr in fts_rows:
                        if fr["rowid"] in allowed_cids:
                            r_idx += 1
                            fts_rank[fr["rowid"]] = r_idx
                except Exception:
                    pass

            # 3. RRF Fusion (aggregate by doc_id, keeping best chunk per doc)
            row_by_cid = {r["chunk_id"]: r for r in rows}
            cand_cids = set(vec_rank.keys()) | set(fts_rank.keys())
            # Boost chunks that explicitly contain any ASCII/alphanumeric entity tokens from query
            entity_terms = [t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}", query)]
            doc_best: dict[int, tuple[float, sqlite3.Row, float, int | None]] = {}

            for cid in cand_cids:
                rrf = 0.0
                if cid in vec_rank:
                    rrf += 1.0 / (RRF_K + vec_rank[cid])
                if cid in fts_rank:
                    rrf += 1.0 / (RRF_K + fts_rank[cid])
                r = row_by_cid[cid]
                if entity_terms:
                    haystack = f"{r['title']} {r['summary']} {r['display']}".lower()
                    matched_entities = sum(1 for et in entity_terms if et in haystack)
                    if matched_entities > 0:
                        rrf += 0.012 * (matched_entities / len(entity_terms))
                did = r["doc_id"]
                if did not in doc_best or rrf > doc_best[did][0]:
                    doc_best[did] = (rrf, r, vec_score_map.get(cid, 0.0), fts_rank.get(cid))

            pool_k = min(24, max(top_k * 3, 18)) if (rerank and self.gemini_api_key) else top_k
            ranked = sorted(doc_best.values(), key=lambda x: x[0], reverse=True)[:pool_k]

            results = []
            for rrf, r, vsim, frank in ranked:
                results.append(
                    {
                        "title": r["title"],
                        "rel_path": r["rel_path"],
                        "abs_path": r["abs_path"],
                        "source": r["source"],
                        "category": r["category"],
                        "priority": r["priority"],
                        "published": r["published"],
                        "status": r["status"],
                        "author": r["author"],
                        "url": r["url"],
                        "has_video": bool(r["has_video"]),
                        "cover": r["cover"],
                        "summary": r["summary"],
                        "snippet": r["display"][:500],
                        "score": round(rrf * 100, 3),
                        "vector_sim": round(vsim, 4),
                        "keyword_rank": frank,
                    }
                )

        rerank_meta: dict[str, Any] = {"used": False}
        if rerank and self.gemini_api_key and len(results) > 1:
            results, rerank_meta = self._decision1_rerank(query, results, reading_goal=reading_goal)

        return {
            "query": query,
            "results": results[:top_k],
            "total_candidates": len(rows),
            "rerank": rerank_meta,
        }

    def list_notes(
        self,
        source: str | None = None,
        category: str | None = None,
        subfolder: str | None = None,
        min_priority: int | None = None,
        status: str | None = None,
        has_video: bool | None = None,
        date_from: str | None = None,
        sort_by: str = "published",
        limit: int = 30,
        auto_sync: bool = True,
    ) -> list[dict[str, Any]]:
        if auto_sync and not self.read_only:
            self.sync(force=False)
        where_clauses = []
        params: list[Any] = []
        if source:
            where_clauses.append("source = ?")
            params.append(source)
        if category:
            where_clauses.append("category = ?")
            params.append(category)
        if subfolder:
            where_clauses.append("LOWER(subfolder) = LOWER(?)")
            params.append(subfolder)
        if min_priority is not None:
            where_clauses.append("priority >= ?")
            params.append(float(min_priority))
        if status:
            where_clauses.append("status = ?")
            params.append(status)
        if has_video is not None:
            where_clauses.append("has_video = ?")
            params.append(1 if has_video else 0)
        if date_from:
            where_clauses.append("published >= ?")
            params.append(date_from)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        order_sql = "priority DESC, published DESC" if sort_by == "priority" else "published DESC, priority DESC"
        params.append(max(1, min(limit, 100)))

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT rel_path, abs_path, title, source, author, published,
                       category, summary, priority, status, has_video, url
                FROM docs
                {where_sql}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _is_within(path: Path, root: Path | None) -> bool:
        if root is None:
            return False
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def read_note(self, rel_path: str) -> dict[str, Any]:
        # Accept relative path under Star/, Clippings/, or raw/, or absolute path inside allowed roots
        p = Path(rel_path)
        star_resolved = self.scope_root.resolve()
        clippings_resolved = self.clippings_root.resolve() if self.clippings_root is not None else None
        raw_resolved = self.raw_root.resolve() if self.raw_root.exists() else None

        if p.is_absolute():
            target = p.resolve()
        elif rel_path.startswith("raw/") and raw_resolved is not None:
            target = (raw_resolved / rel_path.removeprefix("raw/")).resolve()
        elif rel_path.startswith("Star/"):
            target = (star_resolved / rel_path.removeprefix("Star/")).resolve()
        elif rel_path.startswith("Clippings/") and clippings_resolved is not None:
            target = (clippings_resolved / rel_path.removeprefix("Clippings/")).resolve()
        else:
            cleaned = rel_path.lstrip("/")
            star_cand = (star_resolved / cleaned).resolve()
            clip_cand = (clippings_resolved / cleaned).resolve() if clippings_resolved is not None else None
            if self._is_within(star_cand, star_resolved) and star_cand.exists() and star_cand.is_file():
                target = star_cand
            elif clip_cand is not None and self._is_within(clip_cand, clippings_resolved) and clip_cand.exists() and clip_cand.is_file():
                target = clip_cand
            else:
                target = star_cand

        allowed = (
            self._is_within(target, star_resolved)
            or self._is_within(target, clippings_resolved)
            or self._is_within(target, raw_resolved)
        )
        if not allowed:
            return {"error": f"Access denied: path must be inside Star/, Clippings/, or {self.raw_root}"}
        if not target.exists() or not target.is_file():
            return {"error": f"Note not found: {rel_path}"}

        content = target.read_text(encoding="utf-8", errors="ignore")
        if self._is_within(target, star_resolved):
            out_rel = "Star/" + target.relative_to(star_resolved).as_posix()
        elif self._is_within(target, clippings_resolved):
            out_rel = "Clippings/" + target.relative_to(clippings_resolved).as_posix()
        else:
            out_rel = "raw/" + target.relative_to(raw_resolved).as_posix()
        return {
            "rel_path": out_rel,
            "abs_path": str(target),
            "content": content,
        }

    def stats(self, auto_sync: bool = True) -> dict[str, Any]:
        if auto_sync and not self.read_only:
            self.sync(force=False)
        with self._connect() as conn:
            total_docs = conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            by_source = {
                r["source"]: r["cnt"]
                for r in conn.execute("SELECT source, COUNT(*) AS cnt FROM docs GROUP BY source ORDER BY cnt DESC")
            }
            by_category = {
                r["category"]: r["cnt"]
                for r in conn.execute("SELECT category, COUNT(*) AS cnt FROM docs GROUP BY category ORDER BY cnt DESC")
            }
            last_sync_row = conn.execute("SELECT value FROM meta_info WHERE key='last_sync'").fetchone()
            db_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
            return {
                "star_root": str(self.scope_root),
                "scope_root": str(self.scope_root),
                "clippings_root": str(self.clippings_root),
                "raw_root": str(self.raw_root),
                "db_path": str(self.db_path),
                "db_size_mb": db_mb,
                "model": self.model_name,
                "last_sync": last_sync_row["value"] if last_sync_row else None,
                "total_docs": total_docs,
                "total_chunks": total_chunks,
                "by_source": by_source,
                "by_category": by_category,
            }
