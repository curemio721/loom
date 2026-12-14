#!/usr/bin/env python3
"""
On-demand video transcription for promoted (`star: true` / `#loom`) Obsidian Clippings notes.

Policy:
  - Strictly scans ONLY promoted notes (`star: true`, `loom_rag: true`, or `#loom` tag).
  - Unstarred / unpromoted notes are NEVER downloaded or transcribed.
  - Detects embedded `<video src="...">` tags as well as YouTube / Bilibili video links.
  - On-demand invokes `gemini-transcribe-1` (via `loom_ingest.transcribe_audio_gemini`),
    writes a collapsed `> [!abstract]- Loom 视频转录` callout into the note, sets
    `loom_video_transcribed: true` in frontmatter, and triggers incremental `loom-rag` sync.

Usage:
  # Check which starred notes have untranscribed videos (zero network / zero API):
  /Users/shen/Projects/loom/loom-rag/.venv/bin/python scripts/loom_transcribe_starred_videos.py --dry-run

  # Transcribe pending starred video notes and sync into Loom RAG:
  /Users/shen/Projects/loom/loom-rag/.venv/bin/python scripts/loom_transcribe_starred_videos.py [--limit N] [--no-sync]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from loom_enrich_images import (  # noqa: E402
    RAG_DIR,
    VAULT_ROOT,
    _parse_bool_flag,
    is_note_promoted,
    parse_frontmatter,
)

DEFAULT_X_CLIPPINGS_ROOT = VAULT_ROOT / "Clippings" / "X"
CONFIG_PATH = Path.home() / ".config/loom/config.json"
DEFAULT_COOKIES_FILE = Path.home() / ".config/loom/cookies.txt"

_VIDEO_TAG_SRC_RE = re.compile(r'<video\b[^>]*\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)
_VIDEO_LINK_RE = re.compile(
    r"https?://(?:www\.|m\.)?"
    r"(?:youtube\.com/(?:watch\?[^\s)\]>\"']+|live/[^\s)\]>\"']+)"
    r"|youtu\.be/[^\s)\]>\"']+"
    r"|bilibili\.com/video/[^\s)\]>\"']+"
    r"|b23\.tv/[^\s)\]>\"']+)",
    re.IGNORECASE,
)
_DIRECT_MEDIA_EXT_RE = re.compile(r"\.(?:mp4|m4a|webm|mov|mp3|wav|ogg|m3u8)(?:\?|$|#)", re.IGNORECASE)


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def extract_video_urls(body: str) -> list[str]:
    """Extract deduplicated video URLs from `<video src=...>` tags and YouTube/Bilibili links."""
    seen: set[str] = set()
    urls: list[str] = []

    for url in _VIDEO_TAG_SRC_RE.findall(body):
        clean = url.strip()
        if clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)

    for url in _VIDEO_LINK_RE.findall(body):
        clean = url.strip().rstrip(".,;)")
        if clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)

    return urls


def inspect_note_videos(md_path: Path) -> tuple[str, bool, bool, list[str]]:
    """
    Inspect a markdown note for on-demand video transcription eligibility.
    Returns `(title, is_promoted, already_transcribed, video_urls)`.
    Unpromoted notes return `(title, False, False, [])` immediately.
    """
    raw = md_path.read_text(encoding="utf-8", errors="ignore")
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or md_path.stem).strip()

    if not is_note_promoted(meta):
        return title, False, False, []

    already = _parse_bool_flag(meta.get("loom_video_transcribed")) is True
    if "> [!abstract]- Loom 视频转录" in body:
        already = True

    if already:
        return title, True, True, []

    urls = extract_video_urls(body)
    return title, True, False, urls


def scan_pending_video_notes(
    root: Path = DEFAULT_X_CLIPPINGS_ROOT,
    vault_root: Path = VAULT_ROOT,
    limit: int = 0,
) -> dict[str, Any]:
    """Scan `root` for promoted (`star: true` / `#loom`) notes with untranscribed videos."""
    pending: list[dict[str, Any]] = []
    skipped_unpromoted = 0
    skipped_already = 0
    skipped_no_video = 0

    all_mds = sorted(
        p
        for p in root.rglob("*.md")
        if not any(part.startswith(".") for part in p.relative_to(root).parts)
    )

    for md in all_mds:
        title, promoted, already, urls = inspect_note_videos(md)
        if not promoted:
            skipped_unpromoted += 1
            continue
        if already:
            skipped_already += 1
            continue
        if not urls:
            skipped_no_video += 1
            continue

        try:
            rel_path = md.relative_to(vault_root).as_posix()
        except ValueError:
            rel_path = md.name

        pending.append(
            {
                "note_path": str(md),
                "rel_path": rel_path,
                "title": title,
                "video_urls": urls,
            }
        )
        if limit > 0 and len(pending) >= limit:
            break

    return {
        "root": str(root),
        "total_scanned": len(all_mds),
        "skipped_unpromoted": skipped_unpromoted,
        "skipped_already": skipped_already,
        "skipped_no_video": skipped_no_video,
        "pending_count": len(pending),
        "pending": pending,
    }


def download_video_audio(url: str, tmp_dir: Path, idx: int, cookies_file: Path = DEFAULT_COOKIES_FILE) -> Path | None:
    """Download/extract compact audio track for `gemini-transcribe-1`."""
    vid = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    is_direct = bool(_DIRECT_MEDIA_EXT_RE.search(url)) or "video.twimg.com" in url.lower()

    if is_direct and shutil.which("ffmpeg"):
        out_m4a = tmp_dir / f"audio_{idx:02d}_{vid}.m4a"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            url,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
            str(out_m4a),
        ]
        res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and out_m4a.exists() and out_m4a.stat().st_size > 0:
            return out_m4a

    import loom_ingest  # local import so dry-run stays lightweight

    return loom_ingest.download_audio_for_transcribe(url, tmp_dir, f"{idx:02d}_{vid}", cookies_file)


def update_markdown_with_transcript(
    md_path: Path,
    transcripts: list[tuple[str, str]],
    model_name: str = "gemini-transcribe-1",
) -> bool:
    """Mark `loom_video_transcribed: true` in frontmatter and append collapsed transcript callout."""
    raw = md_path.read_text(encoding="utf-8", errors="ignore")
    original = raw

    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            fm = raw[:end_idx]
            if not re.search(r"^\s*loom_video_transcribed\s*:", fm, re.M):
                raw = fm + "\nloom_video_transcribed: true" + raw[end_idx:]
            else:
                raw = re.sub(
                    r"^(\s*loom_video_transcribed\s*:\s*).*$",
                    r"\1true",
                    fm,
                    flags=re.M,
                ) + raw[end_idx:]
    else:
        raw = "---\nloom_video_transcribed: true\n---\n\n" + raw

    non_empty = [(u, t.strip()) for u, t in transcripts if t and t.strip()]
    if non_empty and "> [!abstract]- Loom 视频转录" not in raw:
        callout_lines = [f"> [!abstract]- Loom 视频转录（{model_name} · 共 {len(non_empty)} 段）"]
        for i, (_, text) in enumerate(non_empty, 1):
            if len(non_empty) > 1:
                callout_lines.append(f"> **视频 {i}**")
            for ln in text.splitlines():
                callout_lines.append(f"> {ln}" if ln.strip() else ">")
            if i < len(non_empty):
                callout_lines.append(">")
        raw = raw.rstrip() + "\n\n" + "\n".join(callout_lines) + "\n"

    if raw != original:
        md_path.write_text(raw, encoding="utf-8")
        return True
    return False


def transcribe_starred_videos(
    root: Path = DEFAULT_X_CLIPPINGS_ROOT,
    vault_root: Path = VAULT_ROOT,
    limit: int = 0,
    max_videos_per_note: int = 3,
    dry_run: bool = False,
    sync_rag: bool = True,
) -> dict[str, Any]:
    """Scan and optionally transcribe pending promoted (`star: true`) video notes."""
    scan = scan_pending_video_notes(root=root, vault_root=vault_root, limit=limit)
    result: dict[str, Any] = {
        **scan,
        "dry_run": dry_run,
        "notes_transcribed": 0,
        "notes_failed": 0,
        "videos_transcribed": 0,
        "rag": None,
    }
    if dry_run or not scan["pending"]:
        return result

    cfg = load_config()
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("Missing gemini_api_key in ~/.config/loom/config.json")
    model_name = str(cfg.get("transcribe_model") or "gemini-transcribe-1").strip()

    import loom_ingest

    for item in scan["pending"]:
        md_path = Path(item["note_path"])
        urls = item["video_urls"][: max(1, max_videos_per_note)]
        transcripts: list[tuple[str, str]] = []

        with tempfile.TemporaryDirectory(prefix="loom_vid_asr_") as tmp:
            tmp_dir = Path(tmp)
            for idx, url in enumerate(urls, 1):
                try:
                    audio_fp = download_video_audio(url, tmp_dir, idx)
                    if not audio_fp:
                        continue
                    raw_asr, _usage = loom_ingest.transcribe_audio_gemini(audio_fp, cfg)
                    formatted = loom_ingest.format_transcript_paragraphs(raw_asr)
                    if formatted.strip():
                        transcripts.append((url, formatted))
                        result["videos_transcribed"] += 1
                except Exception as e:
                    print(f"  [WARN] Video transcribe failed for {md_path.name} ({url[:60]}): {e}")

        if transcripts:
            update_markdown_with_transcript(md_path, transcripts, model_name=model_name)
            result["notes_transcribed"] += 1
        else:
            result["notes_failed"] += 1

    if sync_rag and result["notes_transcribed"] > 0:
        print("=== Running Incremental Loom RAG Sync ===")
        if str(RAG_DIR) not in sys.path:
            sys.path.insert(0, str(RAG_DIR))
        from rag_engine import ObsidianRAG

        rag = ObsidianRAG()
        rag_res = rag.sync(force=False)
        result["rag"] = rag_res
        print(
            f"  [RAG] docs={rag_res['total_docs']} | chunks={rag_res['total_chunks']} | "
            f"updated={rag_res['updated']} | new_chunks={rag_res['new_chunks_embedded']} ({rag_res['elapsed_sec']}s)"
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="On-demand gemini-transcribe-1 video transcription for promoted (`star: true`) Obsidian notes"
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_X_CLIPPINGS_ROOT, help="Clippings directory to scan")
    parser.add_argument("--vault", type=Path, default=VAULT_ROOT, help="Obsidian vault root")
    parser.add_argument("--limit", type=int, default=0, help="Max notes to process (0 = all)")
    parser.add_argument("--max-videos-per-note", type=int, default=3, help="Max videos transcribed per note")
    parser.add_argument("--dry-run", action="store_true", help="Scan & list pending starred video notes only")
    parser.add_argument("--no-sync", action="store_true", help="Skip loom-rag incremental sync after transcription")
    args = parser.parse_args()

    mode = "DRY-RUN" if args.dry_run else "RUN"
    print(f"=== Loom Starred Video Transcription ({mode}) | Root: {args.root} ===")
    res = transcribe_starred_videos(
        root=args.root,
        vault_root=args.vault,
        limit=args.limit,
        max_videos_per_note=args.max_videos_per_note,
        dry_run=args.dry_run,
        sync_rag=not args.no_sync,
    )
    print(
        f"  Pending promoted video notes: {res['pending_count']} | "
        f"Skipped: unpromoted={res['skipped_unpromoted']}, already={res['skipped_already']}, no_video={res['skipped_no_video']}"
    )
    if args.dry_run:
        for item in res["pending"]:
            print(f"    - {item['rel_path']} ({len(item['video_urls'])} video(s))")
    else:
        print(
            f"  Done: notes_transcribed={res['notes_transcribed']}, "
            f"videos_transcribed={res['videos_transcribed']}, failed={res['notes_failed']}"
        )


if __name__ == "__main__":
    main()
