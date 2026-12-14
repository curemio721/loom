#!/usr/bin/env python3
"""
Idempotent migration script for Obsidian Clippings/ frontmatter & header cleanup.

Normalizes all `.md` files under Clippings/ (X/, Xiaohongshu/, Others/, etc.):
  - Adds `star: false` (or `star: true` if already `star: true` or promoted via `loom_rag`/`loom`/`in_loom`/tags).
  - Replaces `status: unread` / `status: read` with boolean `read: false` / `read: true` (adds `read: false` if missing).
  - Removes `summary` from frontmatter.
  - Safely strips auto-generated `<br>**AI 摘要**：...` suffix from the `> **作者**：... [查看原帖](...)` header line.
  - Idempotently strips legacy `> [!note]- 查看原文（...）` collapsed original-text callout blocks while preserving all other content.
  - Optionally (`--strip-visual-notes`) idempotently strips `> [!abstract]- Loom 视觉解析...` / `> [!abstract|note]- 图片 OCR 文本...` callout blocks and removes `loom_img_enriched:` from frontmatter.

Usage:
  python3 scripts/migrate_clippings_frontmatter.py --dry-run
  python3 scripts/migrate_clippings_frontmatter.py
  python3 scripts/migrate_clippings_frontmatter.py --strip-visual-notes --dry-run
  python3 scripts/migrate_clippings_frontmatter.py --strip-visual-notes
"""
from __future__ import annotations

import argparse
import difflib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_CLIPPINGS_ROOT = Path(
    "/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown/Clippings"
)

_HEADER_AI_SUMMARY_RE = re.compile(
    r"^(>\s*\*\*作者\*\*：[^\n]*?\[查看原帖\]\([^)]+\))<br>\*\*AI 摘要\*\*：[^\n]*$",
    re.MULTILINE,
)

_ORIG_CALLOUT_START_RE = re.compile(
    r"^>\s*\[!note\]-?\s*查看原文(?:\s*$|（[^）]*）\s*$|\([^)]*\)\s*$)"
)
_VISUAL_CALLOUT_START_RE = re.compile(
    r"^>\s*\[!(?:abstract|note)\][-+]?\s*(?:Loom\s*视觉解析|图片\s*OCR\s*文本)"
)
_ANY_CALLOUT_START_RE = re.compile(r"^>\s*\[!")


def _strip_callouts_by_pattern(body: str, start_re: re.Pattern[str]) -> tuple[str, int]:
    """Idempotently remove collapsed callout blocks matching `start_re`."""
    lines = body.split("\n")
    out: list[str] = []
    removed = 0
    i = 0
    n = len(lines)

    while i < n:
        if start_re.match(lines[i]):
            removed += 1
            j = i + 1
            while j < n and lines[j].startswith(">") and not _ANY_CALLOUT_START_RE.match(lines[j]):
                j += 1

            k = j
            while k < n and lines[k].strip() == "":
                k += 1

            if k >= n:
                while out and out[-1].strip() == "":
                    out.pop()
                i = n
            else:
                if out and any(ln.strip() for ln in out):
                    while out and out[-1].strip() == "":
                        out.pop()
                    out.append("")
                i = k
        else:
            out.append(lines[i])
            i += 1

    if removed == 0:
        return body, 0

    had_trailing_nl = body.endswith("\n")
    result = "\n".join(out)
    if had_trailing_nl and not result.endswith("\n"):
        result += "\n"
    return result, removed


def strip_original_text_callouts(body: str) -> tuple[str, int]:
    """
    Idempotently remove `> [!note]- 查看原文（...）` collapsed callout blocks
    without disturbing surrounding content (e.g. `> [!quote]`, `<video>`, or
    `> [!abstract]- Loom 视觉解析`).
    """
    if "查看原文" not in body:
        return body, 0
    return _strip_callouts_by_pattern(body, _ORIG_CALLOUT_START_RE)


def strip_visual_note_callouts(body: str) -> tuple[str, int]:
    """
    Idempotently remove `> [!abstract]- Loom 视觉解析...` and
    `> [!abstract|note]- 图片 OCR 文本...` collapsed callout blocks
    without disturbing surrounding content.
    """
    if "视觉解析" not in body and "OCR" not in body:
        return body, 0
    return _strip_callouts_by_pattern(body, _VISUAL_CALLOUT_START_RE)


def _parse_bool_str(val: str) -> bool | None:
    norm = val.strip().strip("\"'").lower()
    if norm in ("true", "yes", "1", "on"):
        return True
    if norm in ("false", "no", "0", "off"):
        return False
    return None


def _yaml_quote(s: str) -> str:
    s = (s or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{s}"'


def _detect_promotion_from_fm_lines(fm_lines: list[str]) -> bool:
    """Detect whether a note was already promoted to Loom RAG via star/loom_rag/loom/in_loom/tags."""
    in_tags = False
    for ln in fm_lines:
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not ln.startswith((" ", "\t")):
            in_tags = False
            m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", ln)
            if not m:
                continue
            key, raw_val = m.group(1), m.group(2).strip()
            if key == "star":
                parsed = _parse_bool_str(raw_val)
                if parsed is True:
                    return True
            elif key in ("loom_rag", "loom", "in_loom"):
                parsed = _parse_bool_str(raw_val)
                if parsed is True:
                    return True
            elif key == "tags":
                if raw_val:
                    # Inline list or string: tags: [loom, ai] or tags: loom, ai
                    cleaned = raw_val.strip("[]")
                    for tok in re.split(r"[,\s]+", cleaned):
                        nt = tok.strip().strip("\"'").lstrip("#").lower()
                        if nt in ("loom", "loom-rag") or nt.startswith("loom/"):
                            return True
                else:
                    in_tags = True
        elif in_tags:
            m_item = re.match(r"^\s*-\s*(.+?)\s*$", ln)
            if m_item:
                nt = m_item.group(1).strip().strip("\"'").lstrip("#").lower()
                if nt in ("loom", "loom-rag") or nt.startswith("loom/"):
                    return True
    return False


def migrate_note_text(
    raw: str,
    fallback_title: str = "Untitled",
    *,
    strip_visual_notes: bool = False,
) -> tuple[str, dict[str, Any]]:
    """
    Transform a single markdown note's text idempotently.
    Returns (new_text, stats_dict) where stats_dict records what changed.
    """
    newline = "\r\n" if "\r\n" in raw else "\n"
    norm = raw.replace("\r\n", "\n")

    info: dict[str, Any] = {
        "changed": False,
        "added_fm": False,
        "removed_summary": False,
        "converted_status": False,
        "added_read": False,
        "added_star": False,
        "cleaned_header_summary": False,
        "removed_orig_callout": False,
        "removed_visual_callout": False,
        "removed_loom_img_enriched": False,
    }

    if norm.startswith("---\n"):
        end_idx = norm.find("\n---", 4)
        if end_idx != -1:
            fm_block = norm[4:end_idx]
            rest = norm[end_idx + 4 :]  # starts with "\n..." or ""
            fm_lines = fm_block.split("\n") if fm_block else []

            has_read = False
            has_star = False
            status_val: str | None = None
            promoted = _detect_promotion_from_fm_lines(fm_lines)

            # First pass: inspect existing keys
            for ln in fm_lines:
                if not ln.startswith((" ", "\t")):
                    m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", ln)
                    if m:
                        k, v = m.group(1), m.group(2).strip()
                        if k == "read":
                            has_read = True
                        elif k == "star":
                            has_star = True
                        elif k == "status":
                            status_val = v.strip("\"'").lower()

            read_bool = True if status_val == "read" else False

            # Second pass: rebuild frontmatter lines losslessly
            new_fm_lines: list[str] = []
            skip_indented = False
            inserted_read = has_read
            inserted_star = has_star

            for ln in fm_lines:
                if skip_indented:
                    if ln.startswith((" ", "\t")) or not ln.strip():
                        continue
                    skip_indented = False

                if not ln.startswith((" ", "\t")):
                    m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", ln)
                    if m:
                        key = m.group(1)
                        if key == "summary":
                            info["removed_summary"] = True
                            skip_indented = True
                            continue
                        if strip_visual_notes and key == "loom_img_enriched":
                            info["removed_loom_img_enriched"] = True
                            skip_indented = True
                            continue
                        if key == "status":
                            info["converted_status"] = True
                            skip_indented = True
                            if not inserted_read:
                                new_fm_lines.append(f"read: {'true' if read_bool else 'false'}")
                                inserted_read = True
                            if not inserted_star:
                                new_fm_lines.append(f"star: {'true' if promoted else 'false'}")
                                inserted_star = True
                                info["added_star"] = True
                            continue
                        if key in ("cssclasses", "tags") and (not inserted_read or not inserted_star):
                            if not inserted_read:
                                new_fm_lines.append(f"read: {'true' if read_bool else 'false'}")
                                inserted_read = True
                                info["added_read"] = True
                            if not inserted_star:
                                new_fm_lines.append(f"star: {'true' if promoted else 'false'}")
                                inserted_star = True
                                info["added_star"] = True

                new_fm_lines.append(ln)

            if not inserted_read:
                new_fm_lines.append(f"read: {'true' if read_bool else 'false'}")
                info["added_read"] = True
            if not inserted_star:
                new_fm_lines.append(f"star: {'true' if promoted else 'false'}")
                info["added_star"] = True

            new_rest, n_sub = _HEADER_AI_SUMMARY_RE.subn(r"\1", rest)
            if n_sub > 0:
                info["cleaned_header_summary"] = True
            new_rest, n_orig = strip_original_text_callouts(new_rest)
            if n_orig > 0:
                info["removed_orig_callout"] = True
            if strip_visual_notes:
                new_rest, n_vis = strip_visual_note_callouts(new_rest)
                if n_vis > 0:
                    info["removed_visual_callout"] = True

            new_norm = "---\n" + "\n".join(new_fm_lines) + "\n---" + new_rest
        else:
            # Unclosed frontmatter delimiter: treat as plain body
            new_rest, n_sub = _HEADER_AI_SUMMARY_RE.subn(r"\1", norm)
            if n_sub > 0:
                info["cleaned_header_summary"] = True
            new_rest, n_orig = strip_original_text_callouts(new_rest)
            if n_orig > 0:
                info["removed_orig_callout"] = True
            if strip_visual_notes:
                new_rest, n_vis = strip_visual_note_callouts(new_rest)
                if n_vis > 0:
                    info["removed_visual_callout"] = True
            info["added_fm"] = True
            info["added_read"] = True
            info["added_star"] = True
            new_norm = f"---\ntitle: {_yaml_quote(fallback_title)}\nread: false\nstar: false\n---\n\n{new_rest}"
    else:
        new_rest, n_sub = _HEADER_AI_SUMMARY_RE.subn(r"\1", norm)
        if n_sub > 0:
            info["cleaned_header_summary"] = True
        new_rest, n_orig = strip_original_text_callouts(new_rest)
        if n_orig > 0:
            info["removed_orig_callout"] = True
        if strip_visual_notes:
            new_rest, n_vis = strip_visual_note_callouts(new_rest)
            if n_vis > 0:
                info["removed_visual_callout"] = True
        info["added_fm"] = True
        info["added_read"] = True
        info["added_star"] = True
        new_norm = f"---\ntitle: {_yaml_quote(fallback_title)}\nread: false\nstar: false\n---\n\n{new_rest}"

    out_text = new_norm.replace("\n", newline) if newline == "\r\n" else new_norm
    info["changed"] = out_text != raw
    return out_text, info


def migrate_directory(
    root: Path,
    dry_run: bool = False,
    samples: int = 2,
    *,
    strip_visual_notes: bool = False,
) -> dict[str, Any]:
    if not root.exists():
        raise FileNotFoundError(f"Clippings root not found: {root}")

    per_dir: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "changed": 0,
            "unchanged": 0,
            "removed_summary": 0,
            "converted_status": 0,
            "added_read": 0,
            "added_star": 0,
            "added_fm": 0,
            "cleaned_header_summary": 0,
            "removed_orig_callout": 0,
            "removed_visual_callout": 0,
            "removed_loom_img_enriched": 0,
        }
    )
    sample_diffs: dict[str, list[tuple[str, str]]] = defaultdict(list)

    all_mds = sorted(
        p
        for p in root.rglob("*.md")
        if not any(part.startswith(".") for part in p.relative_to(root).parts)
    )

    for md in all_mds:
        rel = md.relative_to(root)
        subdir = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        bucket = per_dir[subdir]
        bucket["total"] += 1

        raw = md.read_bytes().decode("utf-8", errors="ignore")
        new_text, info = migrate_note_text(
            raw,
            fallback_title=md.stem,
            strip_visual_notes=strip_visual_notes,
        )

        if info["changed"]:
            bucket["changed"] += 1
            for k in (
                "removed_summary",
                "converted_status",
                "added_read",
                "added_star",
                "added_fm",
                "cleaned_header_summary",
                "removed_orig_callout",
                "removed_visual_callout",
                "removed_loom_img_enriched",
            ):
                if info[k]:
                    bucket[k] += 1
            if len(sample_diffs[subdir]) < samples:
                diff = "\n".join(
                    difflib.unified_diff(
                        raw.splitlines(),
                        new_text.splitlines(),
                        fromfile=f"a/{rel.as_posix()}",
                        tofile=f"b/{rel.as_posix()}",
                        lineterm="",
                    )
                )
                sample_diffs[subdir].append((rel.as_posix(), diff))
            if not dry_run:
                md.write_bytes(new_text.encode("utf-8"))
        else:
            bucket["unchanged"] += 1

    return {
        "root": str(root),
        "dry_run": dry_run,
        "total_files": len(all_mds),
        "per_dir": {k: dict(v) for k, v in sorted(per_dir.items())},
        "sample_diffs": {k: v for k, v in sorted(sample_diffs.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate Obsidian Clippings/ frontmatter to star/read schema")
    parser.add_argument("--root", type=Path, default=DEFAULT_CLIPPINGS_ROOT, help="Clippings root directory")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    parser.add_argument(
        "--strip-visual-notes",
        action="store_true",
        help="Also strip Loom 视觉解析 / 图片 OCR 文本 callouts and remove loom_img_enriched from frontmatter",
    )
    parser.add_argument("--samples", type=int, default=1, help="Number of sample diffs per subdirectory")
    args = parser.parse_args()

    res = migrate_directory(
        args.root,
        dry_run=args.dry_run,
        samples=args.samples,
        strip_visual_notes=args.strip_visual_notes,
    )
    mode = "DRY-RUN" if res["dry_run"] else "APPLIED"
    print(f"=== Clippings Migration ({mode}) | Root: {res['root']} | Total: {res['total_files']} ===")
    for subdir, st in res["per_dir"].items():
        print(
            f"  [{subdir}] total={st['total']} changed={st['changed']} unchanged={st['unchanged']} "
            f"(status->read={st['converted_status']}, +star={st['added_star']}, "
            f"-summary={st['removed_summary']}, -header_ai={st['cleaned_header_summary']}, "
            f"-orig_callout={st['removed_orig_callout']}, "
            f"-visual_callout={st['removed_visual_callout']}, "
            f"-loom_img_enriched={st['removed_loom_img_enriched']}, +fm={st['added_fm']})"
        )
    if args.samples > 0:
        for subdir, diffs in res["sample_diffs"].items():
            for rel_path, diff in diffs:
                print(f"\n--- Sample [{subdir}] {rel_path} ---")
                print(diff)


if __name__ == "__main__":
    main()
