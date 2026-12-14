#!/usr/bin/env python3
"""
Idempotent backfill script for Obsidian `Clippings/X/` notes affected by earlier
X-Article / Tweet transcription bugs.

Strictly preserves existing frontmatter properties (`star`, `read`, `title`,
`category`, `priority`, `published`, `saved`, `loom_img_enriched`, `cover`, etc.)
and existing post-processing callouts (`Loom 视觉解析`, `图片 OCR 文本`).
Never writes deprecated `status` or `summary` fields.

Usage:
  python3 scripts/backfill_x_clippings.py --dry-run
  python3 scripts/backfill_x_clippings.py
"""
from __future__ import annotations

import argparse
import html as html_lib
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import x_likes_apply as apply_mod  # noqa: E402
import x_markdown as xm  # noqa: E402

DEFAULT_NOTES_DIR = apply_mod.OUT_NOTES_DIR


def _split_frontmatter(raw: str) -> tuple[str, str]:
    """Return (frontmatter_block_without_delimiters, body_after_closing_delimiter)."""
    norm = raw.replace("\r\n", "\n")
    if not norm.startswith("---\n"):
        return "", norm
    end_idx = norm.find("\n---", 4)
    if end_idx == -1:
        return "", norm
    fm = norm[4:end_idx]
    rest = norm[end_idx + 4 :]
    if rest.startswith("\n"):
        rest = rest[1:]
    return fm, rest


def _extract_fm_value(fm: str, key: str) -> str:
    m = re.search(rf"^{re.escape(key)}:\s*(.+)$", fm, re.M)
    if not m:
        return ""
    val = m.group(1).strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        val = val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return val


def _update_fm_field(fm: str, key: str, new_line: str, insert_before: tuple[str, ...] = ("cssclasses", "tags")) -> str:
    pattern = re.compile(rf"^{re.escape(key)}:\s*.*$", re.M)
    if pattern.search(fm):
        return pattern.sub(lambda _: new_line, fm, count=1)
    lines = fm.splitlines()
    for i, ln in enumerate(lines):
        if any(ln.startswith(f"{k}:") for k in insert_before):
            lines.insert(i, new_line)
            return "\n".join(lines)
    lines.append(new_line)
    return "\n".join(lines)


def _extract_trailing_callouts(body: str) -> tuple[str, list[str]]:
    """Extract existing `Loom 视觉解析` and `图片 OCR 文本` callouts to preserve across backfill."""
    preserved: list[str] = []
    cleaned = body
    for marker in ("> [!abstract]- Loom 视觉解析", "> [!note]- 图片 OCR 文本"):
        pat = re.compile(rf"\n*{re.escape(marker)}[^\n]*(?:\n>[^\n]*)*", re.M)
        m = pat.search(cleaned)
        if m:
            preserved.append(m.group(0).strip())
            cleaned = cleaned[: m.start()] + cleaned[m.end() :]
    return cleaned.strip(), preserved


def _extract_lead_and_cover(body: str) -> tuple[str, str]:
    """Extract existing `# title`, `> **作者**...`, `> [!quote]- 原推导语`, and cover embed."""
    lead_block = ""
    m_lead = re.search(r"(> \[!quote\]- 原推导语[^\n]*(?:\n>[^\n]*)*)", body)
    if m_lead:
        lead_block = m_lead.group(1).strip()
    cover_embed = ""
    m_cov = re.search(r"^(!\[\[Attachments/x/article_[^\]/]+/01\.[^\]]+\]\])$", body, re.M)
    if m_cov:
        cover_embed = m_cov.group(1).strip()
    return lead_block, cover_embed


def backfill_likes_sync_article(
    path: Path,
    notes_dir: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    fm, body = _split_frontmatter(raw)
    if not fm or "source: x-article" not in fm or "echo_folder:" in fm:
        return {"status": "skip"}

    url = _extract_fm_value(fm, "url")
    art_id = _extract_fm_value(fm, "tweet_id")
    title = _extract_fm_value(fm, "title")
    author = _extract_fm_value(fm, "author")
    published = _extract_fm_value(fm, "published")
    cover_fm = _extract_fm_value(fm, "cover")
    if not url or not art_id:
        return {"status": "skip_no_url"}

    fx = apply_mod.fetch_fxtwitter_article(url)
    if not fx or not (fx.get("content_state") or {}).get("blocks"):
        return {"status": "fetch_failed", "file": path.name}

    cover_rel = ""
    m_cov_fm = re.search(r"\[\[([^\]]+)\]\]", cover_fm)
    if m_cov_fm:
        cover_rel = m_cov_fm.group(1)
    elif fx.get("cover_url") and not dry_run:
        imgs = apply_mod.download_all_images(art_id, [fx["cover_url"]], start_idx=1)
        if imgs:
            cover_rel = imgs[0]

    if dry_run:
        rendered = xm.render_article_content(fx["content_state"], fx.get("media_entities") or [])
        new_body_md = rendered["markdown"]
        has_video = rendered["has_video"]
    else:
        art_payload = {
            "article_id": art_id,
            "cover_url": fx.get("cover_url") or cover_rel,
            "content_state": fx["content_state"],
            "media_entities": fx.get("media_entities") or [],
        }
        new_body_md, has_video = apply_mod._render_article_body(art_payload, art_id, notes_dir)

    if not new_body_md:
        return {"status": "empty_render", "file": path.name}

    body_no_trailing, trailing_callouts = _extract_trailing_callouts(body)
    lead_block, existing_cover_embed = _extract_lead_and_cover(body_no_trailing)

    # Extract existing header (`# title` + `> **作者**：...`) or rebuild cleanly from existing metadata
    m_hdr = re.match(r"^(# [^\n]+\n+\s*> \*\*作者\*\*：[^\n]+)", body_no_trailing)
    if m_hdr:
        header = m_hdr.group(1).strip()
    else:
        header = f"# {title}\n\n> **作者**：{author} · **发布**：{published} · [查看原帖]({url})"

    parts: list[str] = []
    if lead_block:
        parts.append(html_lib.unescape(lead_block))
    if existing_cover_embed:
        parts.append(existing_cover_embed)
    elif cover_rel:
        parts.append(f"![[{cover_rel}]]")
    parts.append(new_body_md)
    for tc in trailing_callouts:
        parts.append(tc)

    new_fm = fm
    if has_video:
        new_fm = _update_fm_field(new_fm, "has_video", "has_video: true")
    if not cover_fm and cover_rel:
        new_fm = _update_fm_field(new_fm, "cover", f'cover: "[[{cover_rel}]]"')

    new_text = f"---\n{new_fm}\n---\n\n{header}\n\n" + "\n\n".join(parts) + "\n"
    changed = new_text != raw.replace("\r\n", "\n")
    if changed and not dry_run:
        path.write_text(new_text, encoding="utf-8")
    return {
        "status": "updated" if changed else "unchanged",
        "file": path.name,
        "has_video": has_video,
        "body_len_before": len(body),
        "body_len_after": len(new_text),
    }


def backfill_echo_article_videos(path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Replace `[查看原帖视频](...)` placeholders in Echo-migrated X-Articles with `<video>` tags."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if "[查看原帖视频]" not in raw:
        return {"status": "skip"}
    fm, body = _split_frontmatter(raw)
    if not fm or "source: x-article" not in fm or "echo_folder:" not in fm:
        return {"status": "skip"}

    url = _extract_fm_value(fm, "url")
    fx = apply_mod.fetch_fxtwitter_article(url)
    if not fx:
        return {"status": "fetch_failed", "file": path.name}

    media_entities = fx.get("media_entities") or []
    m_idx = xm.index_media_entities(media_entities)
    # Collect videos in the exact order their MEDIA blocks appear in content_state
    ordered_videos: list[dict[str, Any]] = []
    emap = xm.normalize_entity_map((fx.get("content_state") or {}).get("entityMap"))
    for b in (fx.get("content_state") or {}).get("blocks") or []:
        if b.get("type") != "atomic":
            continue
        for er in b.get("entityRanges") or []:
            ent = emap.get(str(er.get("key", "")))
            if not ent or ent.get("type") != "MEDIA":
                continue
            for mi in (ent.get("data") or {}).get("mediaItems") or []:
                info = m_idx.get(str(mi.get("mediaId") or ""))
                if info and info.get("kind") == "video":
                    ordered_videos.append(info)

    if not ordered_videos:
        return {"status": "no_videos_found", "file": path.name}

    vid_iter = iter(ordered_videos)
    replaced = 0

    def repl(_match: re.Match[str]) -> str:
        nonlocal replaced
        v = next(vid_iter, None)
        if not v:
            return _match.group(0)
        replaced += 1
        return xm.render_video_tag(v)

    new_body = re.sub(r"\[查看原帖视频\]\([^)]+\)", repl, body)
    if replaced == 0:
        return {"status": "unchanged", "file": path.name}

    new_fm = _update_fm_field(fm, "has_video", "has_video: true")
    new_text = f"---\n{new_fm}\n---\n{new_body}"
    if not dry_run:
        path.write_text(new_text, encoding="utf-8")
    return {"status": "updated", "file": path.name, "videos_embedded": replaced}


def _fix_multiline_abstract_callout(body: str) -> tuple[str, bool]:
    """Ensure every line inside `> [!abstract] X 长文 ...` (including blank lines) has a leading `> `."""
    pat = re.compile(
        r"(> \[!abstract\] X 长文[^\n]*\n)(.*?)(\n> (?:👉|\[阅读原文\])[^\n]*)",
        re.S,
    )
    changed = False

    def repl(m: re.Match[str]) -> str:
        nonlocal changed
        hdr, middle, footer = m.groups()
        # Guard against accidentally spanning across separate callouts
        if "\n> [!" in middle:
            return m.group(0)
        fixed_lines = [
            ln if ln.startswith(">") else (f"> {ln}" if ln.strip() else ">")
            for ln in middle.splitlines()
        ]
        new_middle = "\n".join(fixed_lines)
        if new_middle != middle:
            changed = True
            return f"{hdr}{new_middle}{footer}"
        return m.group(0)

    new_body = pat.sub(repl, body)
    return new_body, changed


def _fix_quoted_bare_article_link(
    body: str,
    local_art_idx: dict[str, dict[str, Any]],
) -> tuple[str, bool]:
    """Replace bare `> https://x.com/i/article/<id>` inside `> [!quote] 引用推文` with rich article info."""
    pat = re.compile(
        r"(> \[!quote\] 引用推文[^\n]*\n)(> https?://(?:x|twitter)\.com/i/article/(\d+)\s*\n)(> \[查看引用原推\]\((https?://[^\s)]+)\))",
        re.M,
    )
    changed = False

    def repl(m: re.Match[str]) -> str:
        nonlocal changed
        hdr, _bare_line, raw_aid, link_line, q_url = m.groups()
        art_id = f"article_{raw_aid}"
        local = local_art_idx.get(art_id)
        fx = apply_mod.fetch_fxtwitter_article(q_url)
        art_title = (fx.get("title") if fx else "") or (local.get("title") if local else "") or "X 长文"
        preview = (fx.get("preview") if fx else "") or ""

        qlines = [hdr.rstrip("\n")]
        if local:
            qlines.append(f"> **长文**：[[{local['rel_path']}|{art_title}]]")
        else:
            qlines.append(f"> **长文**：{art_title}")
        if preview.strip():
            qlines.extend(apply_mod._callout_lines(preview.strip()))
        qlines.append(link_line)
        changed = True
        return "\n".join(qlines)

    new_body = pat.sub(repl, body)
    return new_body, changed


def backfill_tweet_note(
    path: Path,
    local_art_idx: dict[str, dict[str, Any]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    fm, body = _split_frontmatter(raw)
    if not fm or "source: x\n" not in f"{fm}\n":
        return {"status": "skip"}

    new_body = body
    reasons: list[str] = []

    fixed_abs, ch_abs = _fix_multiline_abstract_callout(new_body)
    if ch_abs:
        new_body = fixed_abs
        reasons.append("multiline_abstract")

    fixed_quote, ch_q = _fix_quoted_bare_article_link(new_body, local_art_idx)
    if ch_q:
        new_body = fixed_quote
        reasons.append("quoted_article")

    if any(ent in new_body for ent in ("&amp;", "&lt;", "&gt;")):
        new_body = new_body.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        reasons.append("html_unescape")

    if not reasons or new_body == body:
        return {"status": "unchanged"}

    new_text = f"---\n{fm}\n---\n{new_body}"
    if not dry_run:
        path.write_text(new_text, encoding="utf-8")
    return {"status": "updated", "file": path.name, "reasons": reasons}


def run_backfill(notes_dir: Path = DEFAULT_NOTES_DIR, *, dry_run: bool = False, workers: int = 4) -> dict[str, Any]:
    all_mds = sorted(notes_dir.glob("*.md"))
    likes_articles: list[Path] = []
    echo_video_articles: list[Path] = []
    tweet_notes: list[Path] = []

    for p in all_mds:
        head = p.read_text(encoding="utf-8", errors="ignore")[:1000]
        if "source: x-article" in head:
            if "echo_folder:" in head:
                echo_video_articles.append(p)
            else:
                likes_articles.append(p)
        elif "source: x\n" in head:
            tweet_notes.append(p)

    stats: dict[str, Any] = {
        "dry_run": dry_run,
        "likes_articles_total": len(likes_articles),
        "likes_articles_updated": 0,
        "likes_articles_failed": [],
        "echo_articles_videos_updated": 0,
        "tweets_updated": 0,
        "tweet_fix_breakdown": {"multiline_abstract": 0, "quoted_article": 0, "html_unescape": 0},
        "sample_updated_articles": [],
    }

    # Pass 1: Backfill all x_likes_sync X-Articles
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(backfill_likes_sync_article, p, notes_dir, dry_run=dry_run) for p in likes_articles]
        for fut in as_completed(futs):
            res = fut.result()
            if res["status"] == "updated":
                stats["likes_articles_updated"] += 1
                if len(stats["sample_updated_articles"]) < 10:
                    stats["sample_updated_articles"].append(res)
            elif res["status"] in ("fetch_failed", "empty_render"):
                stats["likes_articles_failed"].append(res)

    # Pass 2: Backfill missing inline videos in Echo X-Articles
    for p in echo_video_articles:
        res = backfill_echo_article_videos(p, dry_run=dry_run)
        if res["status"] == "updated":
            stats["echo_articles_videos_updated"] += 1

    # Refresh local article index before Pass 3
    apply_mod._LOCAL_ARTICLE_CACHE.clear()
    local_art_idx = apply_mod.get_local_article_index(notes_dir)

    # Pass 3: Backfill source: x tweets
    for p in tweet_notes:
        res = backfill_tweet_note(p, local_art_idx, dry_run=dry_run)
        if res["status"] == "updated":
            stats["tweets_updated"] += 1
            for r in res.get("reasons", []):
                stats["tweet_fix_breakdown"][r] = stats["tweet_fix_breakdown"].get(r, 0) + 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill missing content in Clippings/X notes")
    parser.add_argument("--dir", type=Path, default=DEFAULT_NOTES_DIR, help="Clippings/X directory")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers for article fetch")
    args = parser.parse_args()

    res = run_backfill(args.dir, dry_run=args.dry_run, workers=args.workers)
    mode = "DRY-RUN" if res["dry_run"] else "APPLIED"
    print(f"=== X Clippings Backfill ({mode}) ===")
    print(f"  likes_sync X-Articles: {res['likes_articles_updated']}/{res['likes_articles_total']} updated")
    if res["likes_articles_failed"]:
        print(f"  likes_sync X-Articles failed ({len(res['likes_articles_failed'])}): {res['likes_articles_failed']}")
    print(f"  Echo X-Articles videos embedded: {res['echo_articles_videos_updated']}")
    print(f"  source:x tweets updated: {res['tweets_updated']} -> {res['tweet_fix_breakdown']}")


if __name__ == "__main__":
    main()
