#!/usr/bin/env python3
"""
Loom Raw Material Ingestion Pipeline (`loom_ingest.py`).

Pipeline order (zero wasted re-embedding):
  1. Auto-detect iCloud `.icloud` placeholders and warn clearly.
  2. Classify new PDFs dropped at `Loom/raw/` root (and video URLs without `--topic`)
     into existing or new topic subfolders BEFORE writing parsed Markdown or indexing.
  3. Convert PDFs -> page-anchored Markdown (`## Page N`) and fetch video subtitles
     (YouTube, Bilibili, Vimeo, etc. via yt-dlp) -> 3-minute timestamped Markdown.
  4. Run incremental Loom RAG indexing (`~/.cache/loom/index.db`).
  5. Auto-refresh dual catalog:
       - `iCloud Drive/Loom/raw/CATALOG.md`
       - Obsidian `ai科研/Wiki/Loom-Raw-Catalog.md`

Usage:
  python3 loom_ingest.py [--topic <slug>] [--url <u1> <u2> ...] [--yt <u1> ...] [--force-pdf] [--no-index] [--catalog-only]
"""
from __future__ import annotations

import argparse
import datetime
import html as html_lib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

LOOM_REPO = Path(__file__).resolve().parent.parent
RAG_DIR = LOOM_REPO / "loom-rag"
CONFIG_PATH = Path.home() / ".config/loom/config.json"
LEGACY_CONFIG_PATH = Path.home() / ".config/obsidian-rag/config.json"
DEFAULT_RAW_ROOT = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/Loom/raw"
OBSIDIAN_CATALOG_PATH = Path(
    "/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown/ai科研/Wiki/Loom-Raw-Catalog.md"
)
DEFAULT_CLASSIFIER_MODEL = "gemini-flash-lite-latest"


def load_config() -> dict[str, Any]:
    cfg_file = CONFIG_PATH if CONFIG_PATH.exists() else LEGACY_CONFIG_PATH
    if cfg_file.exists():
        try:
            return json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def get_raw_root(cfg: dict[str, Any]) -> Path:
    return Path(str(cfg.get("raw_root") or DEFAULT_RAW_ROOT)).expanduser()


def load_manifest(raw_root: Path) -> dict[str, Any]:
    mp = raw_root / ".ingest_manifest.json"
    if mp.exists():
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            data.setdefault("pdfs", {})
            data.setdefault("videos", data.pop("youtube", {}))
            data.setdefault("webpages", {})
            return data
        except Exception:
            pass
    return {"pdfs": {}, "videos": {}, "webpages": {}}


def save_manifest(raw_root: Path, m: dict[str, Any]) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    (raw_root / ".ingest_manifest.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def slugify(name: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "-", name).strip("-").lower()
    if len(s) <= max_len:
        return s or "doc"
    cut = s.rfind("-", 0, max_len + 1)
    if cut >= max(12, max_len // 3):
        return s[:cut].rstrip("-") or "doc"
    return s[:max_len].rstrip("-") or "doc"


def clean_topic_slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s[:36] or "general"


COURSE_TOPIC_ALIASES: dict[str, str] = {
    "cs336": "stanford-cs336",
    "stanford-cs336": "stanford-cs336",
    "cs336-llm": "stanford-cs336",
    "cme295": "stanford-cme295",
    "stanford-cme295": "stanford-cme295",
}


def is_bare_arxiv_id(stem: str) -> bool:
    return bool(re.match(r"^\d{4}\.\d{4,5}(?:v\d+)?$", stem.strip(), re.I))


def extract_lecture_number(title: str) -> int | None:
    m = re.search(r"\b(?:lecture|lec)\s*[-:#.]?\s*0*(\d{1,3})\b", title, re.I)
    if m:
        return int(m.group(1))
    m_zh = re.search(r"第\s*0*(\d{1,3})\s*[讲课节集]", title)
    if m_zh:
        return int(m_zh.group(1))
    return None


def build_video_filename(source_tag: str, title: str, vid: str) -> str:
    lec_num = extract_lecture_number(title)
    lec_prefix = f"lec{lec_num:02d}-" if lec_num is not None else ""

    cleaned = title
    if lec_num is not None:
        if "|" in cleaned:
            parts = [p.strip() for p in cleaned.split("|") if p.strip()]
            lec_idx = next(
                (i for i, p in enumerate(parts) if extract_lecture_number(p) is not None),
                None,
            )
            if lec_idx is not None:
                after = re.sub(
                    r"^\s*(?:lecture|lec)\s*[-:#.]?\s*0*\d+\s*[-:|.]?\s*",
                    "",
                    parts[lec_idx],
                    flags=re.I,
                ).strip()
                tail = [after] if after else []
                tail.extend(parts[lec_idx + 1 :])
                if tail:
                    cleaned = " ".join(tail)
        cleaned = re.sub(r"\b(?:lecture|lec)\s*[-:#.]?\s*0*\d+\b", " ", cleaned, flags=re.I)
        cleaned = re.sub(r"第\s*0*\d+\s*[讲课节集]", " ", cleaned)

    concise_slug = slugify(cleaned, max_len=52)
    safe_vid = re.sub(r"[^a-zA-Z0-9_-]+", "", vid)[:20]
    return f"{source_tag}-{lec_prefix}{concise_slug}-{safe_vid}.md"


def extract_pdf_short_title(meta_title: str, page_texts: list[tuple[int, str]]) -> str | None:
    clean_meta = meta_title.strip()
    if (
        clean_meta
        and not is_bare_arxiv_id(clean_meta)
        and not re.match(r"^(?:arxiv:|microsoft\s+word\b|untitled\b)", clean_meta, re.I)
        and len(clean_meta) >= 6
    ):
        return slugify(clean_meta, max_len=48)
    if not page_texts:
        return None
    lines = [ln.strip() for ln in page_texts[0][1].splitlines() if ln.strip()]
    title_parts: list[str] = []
    affil_re = re.compile(
        r"^\d+\s*(?:Department|University|Institute|Center|Centre|School|Lab|Laboratory|Faculty|College)\b",
        re.I,
    )
    for ln in lines[:10]:
        low = ln.lower()
        if low.startswith(("arxiv:", "a preprint", "preprint", "abstract")):
            if title_parts:
                break
            continue
        if "@" in ln or affil_re.match(ln):
            if title_parts:
                break
            continue
        title_parts.append(ln)
        if len(" ".join(title_parts)) >= 72:
            break
    if not title_parts:
        return None
    return slugify(" ".join(title_parts), max_len=48)


CS336_RE = re.compile(r"(?<![a-z0-9])(?:stanford[\s_-]+)?cs[\s_-]*336(?![a-z0-9])", re.I)
CME295_RE = re.compile(r"(?<![a-z0-9])(?:stanford[\s_-]+)?cme[\s_-]*295(?![a-z0-9])", re.I)


def infer_topic_rule(
    title: str,
    excerpt: str = "",
    existing_topics: list[str] | None = None,
    hint: str | None = None,
) -> str | None:
    # 1. Explicit title-level rules first (never let leaked hints or body mentions override)
    if is_bare_arxiv_id(title):
        return "papers"
    title_cs336 = bool(CS336_RE.search(title))
    title_cme295 = bool(CME295_RE.search(title))
    if title_cs336 and not title_cme295:
        return "stanford-cs336"
    if title_cme295 and not title_cs336:
        return "stanford-cme295"

    # 2. Explicit user group hint (from loom_urls.txt)
    if hint:
        hint_slug = clean_topic_slug(hint)
        if hint_slug in COURSE_TOPIC_ALIASES:
            return COURSE_TOPIC_ALIASES[hint_slug]
        if existing_topics and hint_slug in existing_topics:
            return hint_slug

    # 3. Excerpt fallback (only if uniquely matching one course)
    excerpt_head = excerpt[:600]
    ex_cs336 = bool(CS336_RE.search(excerpt_head))
    ex_cme295 = bool(CME295_RE.search(excerpt_head))
    if ex_cs336 and not ex_cme295:
        return "stanford-cs336"
    if ex_cme295 and not ex_cs336:
        return "stanford-cme295"
    return None


def list_existing_topics(raw_root: Path) -> list[str]:
    if not raw_root.exists():
        return []
    topics = []
    for p in sorted(raw_root.iterdir()):
        if p.is_dir() and not p.name.startswith(".") and p.name not in ("youtube_raw", "video_raw", "parsed-pdfs"):
            topics.append(p.name)
    return topics


def classify_topic(
    title: str,
    excerpt: str,
    existing_topics: list[str],
    cfg: dict[str, Any],
    hint: str | None = None,
) -> str:
    """Classify item into a course-specific or domain folder without cross-course pollution."""
    rule_topic = infer_topic_rule(title, excerpt, existing_topics, hint=hint)
    if rule_topic:
        return rule_topic

    api_key = str(cfg.get("gemini_api_key") or "").strip()
    model = str(cfg.get("classifier_model") or DEFAULT_CLASSIFIER_MODEL).strip()
    if not api_key:
        return "inbox"

    prompt = (
        "You are organizing a personal technical study library (Loom) into concise English lowercase topic folders.\n"
        f"Existing folders: {existing_topics if existing_topics else ['(none yet)']}\n\n"
        f"New item title: {title}\n"
        f"Excerpt:\n{excerpt[:1800]}\n\n"
        "Rules:\n"
        "1. NEVER put a different university course into another course's folder (e.g., never put CME295 or CS224N inside stanford-cs336). Each distinct course gets its own `<school>-<course>` folder.\n"
        "2. NEVER put standalone papers, general study guides/cheatsheets, or one-off conference talks into a specific course folder.\n"
        "3. Use `papers` for standalone arXiv/research papers, `talks` for standalone conference talks/interviews, `llm-foundations` for general Transformer/LLM guides/cheatsheets, and `deep-learning` for general DL textbooks.\n"
        "4. Reuse an existing folder ONLY if it truly matches the same course or exact domain; otherwise invent a short kebab-case English slug (2-3 words max).\n"
        "5. Reply with ONLY the folder slug, nothing else."
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 24},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_slug = data["candidates"][0]["content"]["parts"][0]["text"].strip().splitlines()[0]
        slug = clean_topic_slug(raw_slug)
        return COURSE_TOPIC_ALIASES.get(slug, slug)
    except Exception as e:
        print(f"  [WARN] Auto-classify fallback to 'inbox' ({e})")
        return "inbox"


def check_icloud_placeholders(raw_root: Path) -> list[str]:
    evicted = []
    for p in raw_root.rglob("*.icloud"):
        evicted.append(p.relative_to(raw_root).as_posix())
    if evicted:
        print(f"  [WARN] Found {len(evicted)} iCloud cloud-only placeholder(s) not downloaded locally:")
        for e in evicted[:8]:
            print(f"         - {e}")
        print("         Tip: Right-click `iCloud Drive/Loom/raw` in Finder -> 'Keep Downloaded' (始终保留下载).")
    return evicted


def convert_new_pdfs(
    raw_root: Path,
    manifest: dict[str, Any],
    cfg: dict[str, Any],
    explicit_topic: str | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    import pymupdf

    converted = []
    pdfs = sorted(raw_root.rglob("*.pdf"))
    for pdf in pdfs:
        if any(part.startswith(".") for part in pdf.parts):
            continue

        rel = pdf.relative_to(raw_root).as_posix()
        st = pdf.stat()
        prev = manifest["pdfs"].get(rel)
        if not force and prev and prev.get("mtime_ns") == st.st_mtime_ns and prev.get("size") == st.st_size:
            out_md = raw_root / prev["md_rel"]
            if out_md.exists():
                continue

        # Read PDF pages once (also used for classification if dropped at root)
        doc = pymupdf.open(pdf)
        page_texts: list[tuple[int, str]] = []
        sample_parts: list[str] = []
        total_chars = 0
        for i, page in enumerate(doc, 1):
            txt = page.get_text("text").strip()
            if txt:
                total_chars += len(txt)
                page_texts.append((i, txt))
                if i <= 6 and sum(len(s) for s in sample_parts) < 2000:
                    sample_parts.append(txt[:600])
        num_pages = len(doc)
        pdf_meta_title = str((doc.metadata or {}).get("title") or "").strip()
        doc.close()

        # If PDF was dropped directly at Loom/raw/ root -> classify & move into topic subfolder BEFORE indexing!
        if pdf.parent == raw_root:
            existing_topics = list_existing_topics(raw_root)
            topic = (
                clean_topic_slug(explicit_topic)
                if explicit_topic
                else classify_topic(pdf.stem, "\n".join(sample_parts), existing_topics, cfg)
            )
            target_dir = raw_root / topic
            target_dir.mkdir(parents=True, exist_ok=True)
        else:
            topic = pdf.parent.name
            target_dir = pdf.parent

        old_md_rel = prev.get("md_rel") if prev else None
        old_default_md = pdf.parent / f"pdf-{slugify(pdf.stem, max_len=80)}.md"

        target_name = pdf.name
        if is_bare_arxiv_id(pdf.stem):
            short_title = extract_pdf_short_title(pdf_meta_title, page_texts)
            if short_title:
                target_name = f"{pdf.stem}-{short_title}.pdf"

        target_pdf = target_dir / target_name
        if target_pdf != pdf:
            if target_pdf.exists() and target_pdf.resolve() != pdf.resolve():
                print(f"  [WARN] Target PDF already exists, keeping original path: {target_pdf}")
            else:
                shutil.move(str(pdf), str(target_pdf))
                if pdf.parent == raw_root:
                    print(f"  [CLASSIFY] {pdf.name} -> {topic}/{target_pdf.name}")
                else:
                    print(f"  [RENAME] {pdf.name} -> {topic}/{target_pdf.name}")
                manifest["pdfs"].pop(rel, None)
                pdf = target_pdf
                rel = pdf.relative_to(raw_root).as_posix()
                st = pdf.stat()

        out_md = target_dir / f"pdf-{slugify(pdf.stem, max_len=80)}.md"
        for stale_candidate in (raw_root / old_md_rel if old_md_rel else None, old_default_md):
            if stale_candidate is not None and stale_candidate != out_md and stale_candidate.exists():
                stale_candidate.unlink()
                print(f"  [CLEANUP] Removed stale PDF note: {stale_candidate.relative_to(raw_root).as_posix()}")
        today = datetime.date.today().isoformat()
        lines = [
            "---",
            f'title: "{pdf.stem}"',
            "source: pdf",
            f"topic: {topic}",
            f'original_pdf: "{pdf.name}"',
            f"pages: {num_pages}",
            f"ingested: {today}",
            "---",
            "",
            f"# {pdf.stem}",
            "",
            f"> **Source PDF**: `{topic}/{pdf.name}` ({num_pages} pages)",
            "",
        ]
        for i, txt in page_texts:
            lines.append(f"## Page {i}")
            lines.append("")
            lines.append(txt)
            lines.append("")

        out_md.write_text("\n".join(lines), encoding="utf-8")
        md_rel = out_md.relative_to(raw_root).as_posix()
        manifest["pdfs"][rel] = {
            "mtime_ns": st.st_mtime_ns,
            "size": st.st_size,
            "pages": num_pages,
            "chars": total_chars,
            "topic": topic,
            "md_rel": md_rel,
            "ingested": today,
        }
        converted.append({"pdf": rel, "topic": topic, "pages": num_pages, "chars": total_chars, "md": md_rel})
        print(f"  [PDF] {rel} -> {md_rel} ({num_pages}p, {total_chars:,} chars)")
    return converted


def parse_vtt_or_srt_to_sections(sub_path: Path, interval_sec: int = 180) -> list[tuple[str, int, str]]:
    text = sub_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", text)
    entries = []
    for b in blocks:
        lines = [l.strip() for l in b.splitlines() if l.strip()]
        ts_idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if ts_idx is None:
            continue
        ts = lines[ts_idx].split("-->")[0].strip().replace(",", ".")
        m = re.match(r"(?:(\d+):)?(\d+):(\d+)", ts)
        if not m:
            continue
        sec = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        body = re.sub(r"<[^>]+>", "", " ".join(lines[ts_idx + 1 :]))
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            entries.append((sec, body))

    dedup = []
    for sec, txt in entries:
        if dedup and dedup[-1][1] == txt:
            continue
        dedup.append((sec, txt))

    paras = []
    cur_start = None
    cur_words: list[str] = []
    for sec, txt in dedup:
        if cur_start is None:
            cur_start = sec
        if sec - cur_start >= interval_sec and cur_words:
            h, r = divmod(cur_start, 3600)
            mn, s = divmod(r, 60)
            stamp = f"{h}:{mn:02d}:{s:02d}" if h else f"{mn:02d}:{s:02d}"
            paras.append((stamp, cur_start, " ".join(cur_words)))
            cur_start = sec
            cur_words = []
        cur_words.append(txt)
    if cur_words and cur_start is not None:
        h, r = divmod(cur_start, 3600)
        mn, s = divmod(r, 60)
        stamp = f"{h}:{mn:02d}:{s:02d}" if h else f"{mn:02d}:{s:02d}"
        paras.append((stamp, cur_start, " ".join(cur_words)))
    return paras


VIDEO_HOST_KEYWORDS = (
    "youtube.com",
    "youtu.be",
    "bilibili.com",
    "b23.tv",
    "vimeo.com",
    "twitch.tv",
    "dailymotion.com",
)


def is_video_url(url: str) -> bool:
    low = url.lower()
    return any(k in low for k in VIDEO_HOST_KEYWORDS)


def extract_known_video_id(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    if "youtube.com" in host:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
    elif "youtu.be" in host:
        vid = parsed.path.strip("/").split("/")[0]
        if vid:
            return vid
    elif "bilibili.com" in host:
        m = re.search(r"/(BV[0-9A-Za-z]+)", parsed.path)
        if m:
            bvid = m.group(1)
            qs = urllib.parse.parse_qs(parsed.query)
            p_vals = qs.get("p") or []
            if p_vals and p_vals[0].isdigit() and int(p_vals[0]) > 1:
                return f"{bvid}_p{int(p_vals[0])}"
            return bvid
    return None


def load_urls_file(raw_root: Path) -> list[tuple[str, str | None]]:
    """Read URLs from Loom/raw/loom_urls.txt (optional non-URL lines act as topic hints)."""
    url_file = raw_root / "loom_urls.txt"
    if not url_file.exists():
        return []
    entries: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    current_hint: str | None = None
    for raw_line in url_file.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            current_hint = None
            continue
        if line.startswith("#"):
            hint_txt = line.lstrip("#").strip()
            if hint_txt and not hint_txt.startswith("http"):
                current_hint = hint_txt
            continue
        if re.match(r"^https?://", line, re.I):
            clean_url = re.sub(r"\s+#.*$", "", line).strip()
            if clean_url not in seen:
                seen.add(clean_url)
                entries.append((clean_url, current_hint))
        else:
            # Non-URL heading line (e.g., "cs336", "cme295") -> use as soft topic hint
            if len(line) <= 60:
                current_hint = line
    return entries


def collect_resolved_urls(
    url_entries: list[tuple[str, str | None]],
    raw_root: Path,
    manifest: dict[str, Any],
    playlist_success_urls: set[str] | None = None,
    failed_urls: set[str] | None = None,
) -> set[str]:
    """Return URLs from `url_entries` that are confirmed ingested on disk and did not fail in this run."""
    resolved: set[str] = set()
    pl_ok = playlist_success_urls or set()
    failed = failed_urls or set()
    for url, _ in url_entries:
        norm_url = url.split("#")[0]
        if url in failed or norm_url in failed:
            continue
        if is_video_url(url):
            known_vid = extract_known_video_id(url)
            if known_vid and known_vid in manifest.get("videos", {}):
                md_rel = manifest["videos"][known_vid].get("md_rel", "")
                if md_rel and (raw_root / md_rel).exists():
                    resolved.add(url)
            elif "/playlist?" in url.lower() and url in pl_ok:
                resolved.add(url)
        else:
            if norm_url in manifest.get("webpages", {}):
                md_rel = manifest["webpages"][norm_url].get("md_rel", "")
                if md_rel and (raw_root / md_rel).exists():
                    resolved.add(url)
    return resolved


def cleanup_urls_file(raw_root: Path, resolved_urls: set[str]) -> dict[str, Any]:
    """Atomically remove resolved URLs from loom_urls.txt, keeping `#` comments and failed/pending URLs."""
    url_file = raw_root / "loom_urls.txt"
    if not url_file.exists():
        return {"removed": 0, "kept": []}

    raw_text = url_file.read_text(encoding="utf-8-sig", errors="ignore")
    raw_lines = raw_text.splitlines()
    out_lines: list[str] = []
    pending_hint_block: list[str] = []
    removed = 0
    kept_urls: list[str] = []

    def _flush_pending_comments() -> None:
        for ln in pending_hint_block:
            if ln.strip().startswith("#"):
                out_lines.append(ln)
        pending_hint_block.clear()

    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            if pending_hint_block:
                pending_hint_block.append(raw_line)
            elif out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if stripped.startswith("#"):
            if pending_hint_block:
                pending_hint_block.append(raw_line)
            else:
                out_lines.append(raw_line)
            continue
        if re.match(r"^https?://", stripped, re.I):
            clean_url = re.sub(r"\s+#.*$", "", stripped).strip()
            if clean_url in resolved_urls or stripped in resolved_urls:
                removed += 1
            else:
                if pending_hint_block:
                    out_lines.extend(pending_hint_block)
                    pending_hint_block.clear()
                out_lines.append(raw_line)
                kept_urls.append(clean_url)
            continue
        if len(stripped) <= 60:
            _flush_pending_comments()
            pending_hint_block = [raw_line]
        else:
            if pending_hint_block:
                out_lines.extend(pending_hint_block)
                pending_hint_block.clear()
            out_lines.append(raw_line)

    _flush_pending_comments()
    while out_lines and out_lines[-1] == "":
        out_lines.pop()

    new_content = ("\n".join(out_lines) + "\n") if out_lines else ""
    if removed == 0 and new_content == raw_text:
        return {"removed": 0, "kept": kept_urls}

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=url_file.parent,
            prefix=".loom_urls.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(new_content)
            tf.flush()
            os.fsync(tf.fileno())
        shutil.copymode(url_file, tmp_path)
        os.replace(tmp_path, url_file)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {"removed": removed, "kept": kept_urls}


class _SimpleHTMLToMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.parts: list[str] = []
        self._link_href: str | None = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg", "iframe"):
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t == "title":
            self.in_title = True
        elif t in ("h1", "h2", "h3", "h4"):
            lvl = int(t[1])
            self.parts.append(f"\n\n{'#' * lvl} ")
        elif t in ("p", "div", "section", "article", "tr"):
            self.parts.append("\n")
        elif t == "br":
            self.parts.append("\n")
        elif t == "li":
            self.parts.append("\n- ")
        elif t in ("td", "th"):
            self.parts.append(" | ")
        elif t == "a":
            attr_map = dict(attrs)
            href = (attr_map.get("href") or "").strip()
            if href and not href.startswith("#") and not href.startswith("javascript:"):
                self._link_href = href
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg", "iframe"):
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if t == "title":
            self.in_title = False
        elif t in ("h1", "h2", "h3", "h4", "p", "tr"):
            self.parts.append("\n")
        elif t == "a" and self._link_href is not None:
            txt = "".join(self._link_text).strip()
            if txt:
                self.parts.append(f"[{txt}]({self._link_href})")
            self._link_href = None
            self._link_text = []

    def handle_data(self, data: str) -> None:
        if self.skip_depth > 0:
            return
        if self.in_title:
            self.title_parts.append(data)
            return
        if self._link_href is not None:
            self._link_text.append(data)
        else:
            self.parts.append(data)

    def get_result(self) -> tuple[str, str]:
        title = re.sub(r"\s+", " ", html_lib.unescape("".join(self.title_parts))).strip()
        body = html_lib.unescape("".join(self.parts))
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body.splitlines()]
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        return title, cleaned


def ingest_webpages(
    url_entries: list[tuple[str, str | None]],
    raw_root: Path,
    manifest: dict[str, Any],
    cfg: dict[str, Any],
    explicit_topic: str | None = None,
    failed_urls: set[str] | None = None,
) -> list[dict[str, Any]]:
    if not url_entries:
        return []
    added = []
    today = datetime.date.today().isoformat()
    for url, hint in url_entries:
        norm_url = url.split("#")[0]
        prev = manifest["webpages"].get(norm_url)
        if prev and (raw_root / prev.get("md_rel", "")).exists():
            continue

        print(f"  [WEB] Fetching webpage: {url}")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_bytes = resp.read()
                charset = resp.headers.get_content_charset() or "utf-8"
                html_text = raw_bytes.decode(charset, errors="ignore")
        except Exception as e:
            print(f"  [WARN] Failed to fetch webpage {url}: {e}")
            if failed_urls is not None:
                failed_urls.add(url)
            continue

        parser = _SimpleHTMLToMarkdown()
        parser.feed(html_text)
        title, body_md = parser.get_result()
        if not body_md:
            print(f"  [WARN] Empty content extracted from {url}")
            if failed_urls is not None:
                failed_urls.add(url)
            continue
        if not title:
            title = urllib.parse.urlparse(url).netloc

        existing_topics = list_existing_topics(raw_root)
        excerpt = (f"Topic hint: {hint}\n" if hint else "") + body_md[:1600]
        topic = (
            clean_topic_slug(explicit_topic)
            if explicit_topic
            else classify_topic(title, excerpt, existing_topics, cfg, hint=hint)
        )
        out_dir = raw_root / topic
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [CLASSIFY] {title[:60]} -> {topic}/")

        out_md = out_dir / f"web-{slugify(title)}.md"
        lines = [
            "---",
            f'title: "{title.replace(chr(34), chr(39))}"',
            "source: web",
            f"topic: {topic}",
            f'url: "{url}"',
            f"ingested: {today}",
            "---",
            "",
            f"# {title}",
            "",
            f"> **Source URL**: {url}",
            "",
            body_md,
            "",
        ]
        out_md.write_text("\n".join(lines), encoding="utf-8")
        md_rel = out_md.relative_to(raw_root).as_posix()
        manifest["webpages"][norm_url] = {
            "title": title,
            "topic": topic,
            "url": url,
            "chars": len(body_md),
            "md_rel": md_rel,
            "ingested": today,
        }
        added.append({"title": title, "topic": topic, "url": url, "chars": len(body_md), "md": md_rel})
        print(f"  [WEB] {title[:60]} -> {md_rel} ({len(body_md):,} chars)")
    return added


def detect_video_source(url: str, extractor: str = "") -> str:
    low = (url + " " + extractor).lower()
    if "bilibili" in low or "b23.tv" in low:
        return "bilibili"
    if "youtube" in low or "youtu.be" in low:
        return "youtube"
    return clean_topic_slug(extractor or "video")


def format_transcript_paragraphs(text: str, sentences_per_para: int = 6) -> str:
    """Split continuous verbatim ASR text into readable paragraphs for Markdown & chunking."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    # Split on sentence boundaries (. ! ? 。 ！ ？)
    sents = re.split(r"(?<=[.!?。！？])\s+", cleaned)
    paras = []
    for i in range(0, len(sents), sentences_per_para):
        p = " ".join(s.strip() for s in sents[i : i + sentences_per_para] if s.strip())
        if p:
            paras.append(p)
    return "\n\n".join(paras)


def transcribe_audio_gemini(audio_path: Path, cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Upload audio via Gemini Files API, transcribe with gemini-transcribe-1, and clean up."""
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("Missing gemini_api_key in ~/.config/loom/config.json")
    model = str(cfg.get("transcribe_model") or "gemini-transcribe-1").strip()
    audio_bytes = audio_path.read_bytes()
    ext = audio_path.suffix.lower()
    mime_map = {
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".webm": "audio/webm",
        ".flac": "audio/flac",
    }
    mime_type = mime_map.get(ext, "audio/mp4")

    start_req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={api_key}",
        data=json.dumps({"file": {"display_name": audio_path.name}}).encode("utf-8"),
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(audio_bytes)),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(start_req, timeout=30) as resp:
        upload_url = resp.headers["X-Goog-Upload-URL"]

    up_req = urllib.request.Request(
        upload_url,
        data=audio_bytes,
        headers={
            "Content-Length": str(len(audio_bytes)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        method="POST",
    )
    with urllib.request.urlopen(up_req, timeout=180) as resp:
        file_info = json.loads(resp.read().decode("utf-8"))["file"]

    file_name = file_info["name"]
    file_uri = file_info["uri"]
    try:
        while file_info.get("state") == "PROCESSING":
            time.sleep(2)
            with urllib.request.urlopen(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={api_key}", timeout=20
            ) as r:
                file_info = json.loads(r.read().decode("utf-8"))
        if file_info.get("state") != "ACTIVE":
            raise RuntimeError(f"Gemini file not ACTIVE: {file_info}")

        payload = {
            "contents": [
                {
                    "parts": [
                        {"fileData": {"mimeType": mime_type, "fileUri": file_uri}},
                        {"text": "Transcribe this audio verbatim in its original spoken language."},
                    ]
                }
            ]
        }
        gen_req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(gen_req, timeout=600) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        text = "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"]).strip()
        usage = res.get("usageMetadata", {})
        return text, usage
    finally:
        try:
            del_req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={api_key}",
                method="DELETE",
            )
            urllib.request.urlopen(del_req, timeout=15)
        except Exception:
            pass


def download_audio_for_transcribe(url: str, tmp_root: Path, vid: str, cookies_file: Path) -> Path | None:
    """Download compact audio stream for Gemini Transcribe 1 fallback."""
    is_bili = "bilibili" in url.lower() or "b23.tv" in url.lower()
    out_tpl = str(tmp_root / f"audio_{vid}.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "30216/30232/bestaudio[ext=m4a]/bestaudio" if is_bili else "bestaudio[ext=m4a]/bestaudio",
        "-o",
        out_tpl,
    ]
    if is_bili:
        # Bilibili domestic Akamai CDN requires direct connection to match playurl signed IP
        cmd.extend(["--proxy", ""])
        if cookies_file.exists():
            cmd.extend(["--cookies", str(cookies_file)])
    cmd.append(url)
    res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    matches = sorted(tmp_root.glob(f"audio_{vid}.*"))
    if matches:
        return matches[0]
    if res.returncode != 0:
        err_lines = [ln for ln in (res.stderr or "").splitlines() if "ERROR:" in ln]
        if err_lines:
            print(f"  [WARN] Audio download failed for transcribe: {err_lines[-1][:160]}")
    return None


def ingest_videos(
    url_entries: list[tuple[str, str | None]],
    raw_root: Path,
    manifest: dict[str, Any],
    cfg: dict[str, Any],
    explicit_topic: str | None = None,
    force_transcribe: bool = False,
    failed_urls: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not url_entries:
        return [], []

    tmp_root = raw_root / ".video_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    cookies_file = Path.home() / ".config/loom/cookies.txt"

    added = []
    no_subs = []
    today = datetime.date.today().isoformat()
    hint_by_vid: dict[str, str] = {}
    url_by_vid: dict[str, str] = {}

    for url, hint in url_entries:
        known_vid = extract_known_video_id(url)
        if not force_transcribe and known_vid and known_vid in manifest["videos"]:
            prev_md = raw_root / manifest["videos"][known_vid].get("md_rel", "")
            if prev_md.exists():
                continue
        if known_vid:
            url_by_vid[known_vid] = url
            if hint:
                hint_by_vid[known_vid] = hint

        print(f"  [VIDEO] Fetching subtitles & metadata: {url}")
        sub_langs = "zh-CN,zh-Hans,ai-zh,en" if ("bilibili" in url.lower() or "b23.tv" in url.lower()) else "en-orig,en,zh-Hans"
        cmd = [
            "yt-dlp",
            "--ignore-errors",
            "--skip-download",
            "--write-sub",
            "--write-auto-sub",
            "--sub-lang",
            sub_langs,
            "--sub-format",
            "vtt/srt/best",
            "--sleep-subtitles",
            "2",
            "--write-info-json",
            "-o",
            str(tmp_root / "%(id)s.%(ext)s"),
        ]
        # Only expand playlist for pure /playlist?list= URLs; single watch?v=...&list=... stays single-video
        if "/playlist?" not in url.lower():
            cmd.append("--no-playlist")
        if cookies_file.exists() and ("bilibili" in url.lower() or "b23.tv" in url.lower()):
            cmd.extend(["--cookies", str(cookies_file)])
        cmd.append(url)
        res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            err_lines = [ln for ln in (res.stderr or "").splitlines() if "ERROR:" in ln]
            if err_lines:
                print(f"  [WARN] yt-dlp error: {err_lines[-1][:180]}")
            if failed_urls is not None:
                if known_vid and not list(tmp_root.glob(f"{known_vid}*.info.json")):
                    failed_urls.add(url)
                elif "/playlist?" in url.lower():
                    failed_urls.add(url)
        time.sleep(2)

    for info_fp in sorted(tmp_root.glob("*.info.json")):
        info = json.loads(info_fp.read_text(encoding="utf-8", errors="ignore"))
        raw_vid = str(info.get("id") or info_fp.name.replace(".info.json", ""))
        webpage = str(info.get("webpage_url") or "")
        vid = raw_vid
        if "bilibili.com" in webpage.lower():
            bili_vid = extract_known_video_id(webpage)
            if bili_vid:
                vid = bili_vid
        if not force_transcribe and vid in manifest["videos"]:
            continue

        title = str(info.get("title") or vid)
        desc = str(info.get("description") or "")
        extractor = str(info.get("extractor_key") or info.get("extractor") or "")
        source_tag = detect_video_source(webpage, extractor)
        uploader = str(info.get("uploader") or info.get("channel") or "")
        dur = int(info.get("duration") or 0)
        upload_date = str(info.get("upload_date") or "")
        if len(upload_date) == 8:
            upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"

        # Pick best subtitle file unless force_transcribe is requested
        sub_files = [] if force_transcribe else (
            list(tmp_root.glob(f"{raw_vid}.*.vtt")) + list(tmp_root.glob(f"{raw_vid}.*.srt"))
        )
        sections: list[tuple[str, int, str]] = []
        transcribe_text: str | None = None
        transcript_engine = "platform-sub"
        transcribe_usage: dict[str, Any] = {}

        if sub_files:
            sub_files.sort(key=lambda p: (0 if ".en-orig." in p.name or ".en." in p.name or ".zh" in p.name else 1, p.name))
            sections = parse_vtt_or_srt_to_sections(sub_files[0])

        # Automatic fallback to Gemini Transcribe 1 when no subtitles exist (or --transcribe forced)
        if not sections:
            if cfg.get("gemini_api_key") and webpage:
                reason = "--transcribe forced" if force_transcribe else "no subtitles"
                print(f"  [TRANSCRIBE] {title[:55]} ({dur // 60}m, {reason}) -> downloading audio & calling gemini-transcribe-1...")
                audio_fp = download_audio_for_transcribe(webpage, tmp_root, vid, cookies_file)
                if audio_fp is not None:
                    try:
                        raw_asr, transcribe_usage = transcribe_audio_gemini(audio_fp, cfg)
                        if raw_asr:
                            transcribe_text = format_transcript_paragraphs(raw_asr)
                            transcript_engine = str(cfg.get("transcribe_model") or "gemini-transcribe-1")
                            in_tok = transcribe_usage.get("promptTokenCount", 0)
                            out_tok = transcribe_usage.get("candidatesTokenCount", 0)
                            est_usd = (in_tok / 1e6) * 1.25 + (out_tok / 1e6) * 8.5
                            print(f"  [TRANSCRIBE] Done: {len(transcribe_text):,} chars | tokens={in_tok:,} in / {out_tok:,} out (~${est_usd:.4f})")
                    except Exception as te:
                        print(f"  [WARN] Gemini Transcribe failed for {vid}: {te}")
                    finally:
                        if audio_fp.exists():
                            audio_fp.unlink()

        if not sections and not transcribe_text:
            print(f"  [NO-SUB] {title} ({source_tag}, {dur // 60}m) — 无可用字幕且音频转写失败")
            no_subs.append({"id": vid, "title": title, "source": source_tag, "url": webpage, "duration_min": dur // 60})
            if failed_urls is not None:
                if vid in url_by_vid:
                    failed_urls.add(url_by_vid[vid])
                if webpage:
                    failed_urls.add(webpage)
            continue

        # Classify BEFORE writing into final topic subfolder
        vid_hint = hint_by_vid.get(vid)
        hint_prefix = f"User group hint: {vid_hint}\n" if vid_hint else ""
        content_sample = " ".join(t for _, _, t in sections[:2]) if sections else (transcribe_text or "")[:1000]
        sample = (hint_prefix + desc[:800] + "\n" + content_sample)[:1800]
        existing_topics = list_existing_topics(raw_root)
        topic = (
            clean_topic_slug(explicit_topic)
            if explicit_topic
            else classify_topic(title, sample, existing_topics, cfg, hint=vid_hint)
        )
        out_dir = raw_root / topic
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [CLASSIFY] {title[:60]} -> {topic}/")

        out_md = out_dir / build_video_filename(source_tag, title, vid)
        lines = [
            "---",
            f'title: "{title.replace(chr(34), chr(39))}"',
            f"source: {source_tag}",
            f"topic: {topic}",
            f'url: "{webpage}"',
            f'published: "{upload_date}"',
            f'author: "{uploader}"',
            f"duration_min: {dur // 60}",
            f"transcript_engine: {transcript_engine}",
            f"ingested: {today}",
            "---",
            "",
            f"# {title}",
            "",
            f"> **Channel**: {uploader} | **Duration**: {dur // 60} min | **Transcript**: `{transcript_engine}` | **URL**: {webpage}",
            "",
        ]
        total_chars = 0
        if sections:
            for stamp, sec, body in sections:
                total_chars += len(body)
                ts_link = f"[{stamp}]({webpage}&t={sec}s)" if "youtube.com/watch" in webpage else f"[{stamp}]({webpage})"
                lines.append(f"## {ts_link}")
                lines.append("")
                lines.append(body)
                lines.append("")
        elif transcribe_text:
            total_chars = len(transcribe_text)
            lines.append(transcribe_text)
            lines.append("")

        out_md.write_text("\n".join(lines), encoding="utf-8")
        md_rel = out_md.relative_to(raw_root).as_posix()
        manifest["videos"][vid] = {
            "title": title,
            "source": source_tag,
            "topic": topic,
            "url": webpage,
            "duration_min": dur // 60,
            "chars": total_chars,
            "md_rel": md_rel,
            "ingested": today,
        }
        added.append({"id": vid, "title": title, "topic": topic, "source": source_tag, "duration_min": dur // 60, "chars": total_chars, "md": md_rel})
        print(f"  [VIDEO] {title[:60]} -> {md_rel} ({dur // 60}m, {total_chars:,} chars)")

    shutil.rmtree(tmp_root, ignore_errors=True)
    return added, no_subs


def parse_frontmatter(fp: Path) -> dict[str, Any]:
    import yaml

    raw = fp.read_text(encoding="utf-8", errors="ignore")
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            try:
                loaded = yaml.safe_load(raw[4:end_idx])
                if isinstance(loaded, dict):
                    return loaded
            except Exception:
                pass
    return {}


def build_catalog(raw_root: Path, db_path: Path) -> dict[str, Any]:
    """Generate clean grouped Markdown catalog in both Loom/raw/CATALOG.md and Obsidian Wiki."""
    chunk_counts: dict[str, int] = {}
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            for rel_path, cnt in conn.execute(
                "SELECT d.rel_path, COUNT(c.id) FROM docs d LEFT JOIN chunks c ON c.doc_id = d.id "
                "WHERE d.rel_path LIKE 'raw/%' GROUP BY d.id"
            ):
                chunk_counts[rel_path] = cnt
            conn.close()
        except Exception:
            pass

    groups: dict[str, list[dict[str, Any]]] = {}
    total_items = 0
    total_pdfs = 0
    total_videos = 0

    for fp in sorted(raw_root.rglob("*.md")):
        if any(part.startswith(".") or part == "youtube_raw" for part in fp.parts):
            continue
        if fp.name == "CATALOG.md":
            continue
        rel = fp.relative_to(raw_root).as_posix()
        topic = fp.parent.name if fp.parent != raw_root else "root"
        meta = parse_frontmatter(fp)
        source = str(meta.get("source") or ("pdf" if fp.name.startswith("pdf-") else "video")).lower()
        title = str(meta.get("title") or fp.stem).strip()
        chars = fp.stat().st_size
        chunks = chunk_counts.get(f"raw/{rel}", 0)

        if source == "pdf":
            total_pdfs += 1
            pages = meta.get("pages")
            scale = f"{pages} 页" if pages else f"{chars // 1024} KB"
            type_label = "PDF"
            ref = str(meta.get("original_pdf") or "")
            if "/" in ref:
                ref = Path(ref).name
        elif source == "web":
            scale = f"{max(1, chars // 1024)} KB"
            type_label = "WEB"
            ref = str(meta.get("url") or "")
        else:
            total_videos += 1
            dur = meta.get("duration_min")
            scale = f"{dur} 分钟" if dur else f"{chars // 1024} KB"
            type_label = source.upper()
            ref = str(meta.get("url") or "")

        groups.setdefault(topic, []).append(
            {
                "title": title,
                "type": type_label,
                "scale": scale,
                "chunks": chunks,
                "md_rel": rel,
                "ref": ref,
            }
        )
        total_items += 1

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    md_lines = [
        "---",
        'title: "Loom Raw 资料库总目录"',
        "module: loom-catalog",
        f"updated: {datetime.date.today().isoformat()}",
        "cssclasses:",
        "  - x-clipping",
        "tags:",
        "  - loom/catalog",
        "---",
        "",
        "# Loom Raw 资料库总目录",
        "",
        f"> **自动维护目录**（最后刷新：`{now_str}`） · 物理位置：`iCloud Drive/Loom/raw/`（Mac / iPad / GoodReader / PDF Expert 同步）",
        f"> **当前总计**：**{total_items}** 份已入库资料（PDF **{total_pdfs}** 份 · 视频课程 **{total_videos}** 节 · 覆盖 **{len(groups)}** 个主题目录）",
        "",
    ]

    for topic, items in sorted(groups.items()):
        md_lines.append(f"## 📁 `{topic}/` ({len(items)} 份)")
        md_lines.append("")
        md_lines.append("| 类型 | 资料名称 | 体量 | RAG 块数 | 源文件 / 链接 |")
        md_lines.append("| :--- | :--- | :--- | :---: | :--- |")
        for it in items:
            safe_title = it["title"].replace("|", "\\|")
            ref = it["ref"]
            if ref.startswith("http"):
                ref_cell = f"[原网页]({ref})" if it["type"] == "WEB" else f"[原视频]({ref})"
            elif ref:
                ref_cell = f"`{ref}`"
            else:
                ref_cell = f"`{Path(it['md_rel']).name}`"
            rag_cell = f"✅ {it['chunks']}" if it["chunks"] > 0 else "⏳ 待索引"
            md_lines.append(f"| `{it['type']}` | {safe_title} | {it['scale']} | {rag_cell} | {ref_cell} |")
        md_lines.append("")

    content = "\n".join(md_lines)
    (raw_root / "CATALOG.md").write_text(content, encoding="utf-8")
    if OBSIDIAN_CATALOG_PATH.parent.exists():
        OBSIDIAN_CATALOG_PATH.write_text(content, encoding="utf-8")

    return {
        "total_items": total_items,
        "pdfs": total_pdfs,
        "videos": total_videos,
        "topics": sorted(groups.keys()),
        "raw_catalog": str(raw_root / "CATALOG.md"),
        "obsidian_catalog": str(OBSIDIAN_CATALOG_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Loom raw material ingestion & catalog pipeline")
    parser.add_argument("--topic", type=str, default=None, help="Optional explicit topic subfolder (default: AI auto-classify)")
    parser.add_argument("--url", "--yt", dest="urls", nargs="*", default=[], help="Video or playlist URLs (YouTube, Bilibili, etc.)")
    parser.add_argument("--force-pdf", action="store_true", help="Re-convert all PDFs even if unchanged")
    parser.add_argument("--transcribe", action="store_true", help="Force Gemini Transcribe 1 original-audio transcription instead of platform subtitles")
    parser.add_argument("--no-index", action="store_true", help="Skip Loom RAG indexing step")
    parser.add_argument("--catalog-only", action="store_true", help="Only refresh CATALOG.md & Obsidian catalog")
    args = parser.parse_args()

    cfg = load_config()
    raw_root = get_raw_root(cfg)
    raw_root.mkdir(parents=True, exist_ok=True)
    db_path = Path.home() / ".cache/loom/index.db"

    if args.catalog_only:
        cat = build_catalog(raw_root, db_path)
        print("Catalog refreshed:", json.dumps(cat, ensure_ascii=False))
        return

    print(f"=== Loom Raw Root: {raw_root} ===")
    check_icloud_placeholders(raw_root)
    manifest = load_manifest(raw_root)

    print("=== Step 1: Classify & Convert New PDFs ===")
    pdfs = convert_new_pdfs(raw_root, manifest, cfg, explicit_topic=args.topic, force=args.force_pdf)
    if not pdfs:
        print("  (no new or modified PDFs)")

    print("=== Step 2: Classify & Fetch Video Transcripts / Webpages ===")
    file_url_entries = load_urls_file(raw_root)
    cli_url_entries = [(u, None) for u in args.urls]
    seen_u: set[str] = set()
    all_url_entries: list[tuple[str, str | None]] = []
    for u, h in file_url_entries + cli_url_entries:
        if u not in seen_u:
            seen_u.add(u)
            all_url_entries.append((u, h))
    if file_url_entries:
        print(f"  [URLS] Loaded {len(file_url_entries)} URL(s) from loom_urls.txt")

    video_entries = [(u, h) for u, h in all_url_entries if is_video_url(u)]
    web_entries = [(u, h) for u, h in all_url_entries if not is_video_url(u)]

    failed_urls: set[str] = set()
    videos, no_subs = ingest_videos(
        video_entries,
        raw_root,
        manifest,
        cfg,
        explicit_topic=args.topic,
        force_transcribe=args.transcribe,
        failed_urls=failed_urls,
    )
    webpages = ingest_webpages(
        web_entries, raw_root, manifest, cfg, explicit_topic=args.topic, failed_urls=failed_urls
    )
    if not videos and not no_subs and not webpages:
        print("  (no new video transcripts or webpages)")

    save_manifest(raw_root, manifest)

    urls_cleanup = None
    if file_url_entries:
        resolved_urls = collect_resolved_urls(file_url_entries, raw_root, manifest, failed_urls=failed_urls)
        urls_cleanup = cleanup_urls_file(raw_root, resolved_urls)
        print(
            f"  [URLS] Cleaned loom_urls.txt: removed {urls_cleanup['removed']} resolved URL(s), "
            f"kept {len(urls_cleanup['kept'])} failed/pending URL(s)"
        )
        for kept_u in urls_cleanup["kept"]:
            print(f"  [URLS] Kept failed/pending URL (not removed): {kept_u}")

    sync_res = None
    if not args.no_index:
        print("=== Step 3: Incremental Indexing into Loom RAG ===")
        sys.path.insert(0, str(RAG_DIR))
        from rag_engine import ObsidianRAG

        rag = ObsidianRAG()
        db_path = rag.db_path
        sync_res = rag.sync(force=False)
        print(
            f"  [RAG] backend={sync_res['backend']} | docs={sync_res['total_docs']} | "
            f"chunks={sync_res['total_chunks']} | added={sync_res['added']} | "
            f"updated={sync_res['updated']} | deleted={sync_res['deleted']} | "
            f"new_chunks={sync_res['new_chunks_embedded']} ({sync_res['elapsed_sec']}s)"
        )

    print("=== Step 4: Refresh Loom Raw Catalog ===")
    cat = build_catalog(raw_root, db_path)
    print(f"  [CATALOG] {cat['total_items']} items across {cat['topics']}")
    print(f"            -> {cat['obsidian_catalog']}")

    print(
        "\nSUMMARY_JSON:"
        + json.dumps(
            {"pdfs": pdfs, "videos": videos, "webpages": webpages, "no_subs": no_subs, "urls_cleanup": urls_cleanup, "rag": sync_res, "catalog": cat},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
