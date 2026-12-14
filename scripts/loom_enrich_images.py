#!/usr/bin/env python3
"""
Loom Multimodal Image Enrichment Pipeline (`loom_enrich_images.py`).

Zero-API, two-stage workflow designed for Antigravity Agent (Ultra quota):
  - Scope is strictly limited to Obsidian `Star/` folder (`VAULT_ROOT / "Star"`).
    Every `.md` note moved into `Star/` is treated as promoted into Loom RAG;
    notes outside `Star/` (e.g. `Clippings/`) are never scanned or modified.
  - Resolves local image paths with moved-note fallback: checks current relative path
    and vault-relative path first, then falls back to `VAULT_ROOT / "Attachments/..."`
    when relative prefixes like `../../Attachments/...` break after moving from
    `Clippings/X/foo.md` to `Star/foo.md`.
  - Filters local images by file existence, supported extension, non-empty size,
    and minimum pixel dimensions (`--min-side`, default 64px).
  - Completely removes all external Vision/Decision API calls (no `gemini-decision-1`,
    no `gemini-flash-lite-latest`).

Stage 1 — Export pending `Star/` notes & valid local image paths:
  python3 scripts/loom_enrich_images.py --export-pending /tmp/loom_pending_images.json [--limit N] [--min-side 64]

Stage 2 — Apply Agent-transcribed visual notes back to Obsidian `Star/` & sync Loom RAG:
  python3 scripts/loom_enrich_images.py --apply-json /tmp/loom_visual_results.json [--no-sync]

Input JSON formats accepted by `--apply-json`:
  1. List of objects:
     [
       {
         "note_path": "/abs/path/to/Star/note.md",
         "visual_lines": ["- **图 1（`01.png`）**：..."],
         "kept_count": 1
       }
     ]
  2. Dict with `"items"` list, or mapping `{ "<note_path>": { "visual_lines": [...], "kept_count": N } }`
     or `{ "<note_path>": ["line 1", ...] }`.
  Passing an empty `visual_lines` list still marks `loom_img_enriched: true` so the note
  is not re-exported when all images are decorative.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pymupdf
import yaml

LOOM_REPO = Path(__file__).resolve().parent.parent
RAG_DIR = LOOM_REPO / "loom-rag"
VAULT_ROOT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
STAR_ROOT = VAULT_ROOT / "Star"
CLIPPINGS_ROOT = VAULT_ROOT / "Clippings"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic"}
MIN_IMAGE_SIDE = 64
MIN_IMAGE_BYTES = 1
_ATTACHMENTS_REL_RE = re.compile(r"(?:^|/)Attachments/(.+)$", re.IGNORECASE)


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


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and return (meta_dict, body)."""
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            fm_text = raw[4:end_idx]
            body = raw[end_idx + 4 :]
            try:
                loaded = yaml.safe_load(fm_text)
                if isinstance(loaded, dict):
                    return loaded, body
            except Exception:
                return {}, body
    return {}, raw


def is_note_promoted(meta: dict[str, Any]) -> bool:
    """
    Match `loom-rag/rag_engine.py::is_clipping_promoted` admission rules:
      - Primary switch: `star: true` promotes the note.
      - Backward-compatible explicit flags: `loom_rag`, `loom`, `in_loom`
        (`loom_rag: false` opts out even if tagged).
      - Otherwise, `tags` containing `loom`, `loom/*`, or `loom-rag` promotes the note.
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


def is_in_star_folder(md_path: Path, star_root: Path) -> bool:
    """Return True if `md_path` resides inside `star_root`."""
    try:
        md_path.resolve().relative_to(star_root.resolve())
        return True
    except ValueError:
        return False


def build_image_index(vault: Path) -> dict[str, Path]:
    """Map both vault-relative POSIX paths and basenames to local image files."""
    idx: dict[str, Path] = {}
    for root_dir in [vault / "Attachments", vault / "Star", vault / "Clippings"]:
        if not root_dir.exists():
            continue
        for fp in root_dir.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                rel = fp.relative_to(vault).as_posix()
                idx[rel] = fp
                idx[rel.lower()] = fp
                idx.setdefault(fp.name, fp)
                idx.setdefault(fp.name.lower(), fp)
    return idx


def resolve_image_path(ref: str, md_path: Path, vault: Path, img_idx: dict[str, Path]) -> Path | None:
    clean = ref.strip().split("|")[0].split("#")[0].strip()
    if not clean or clean.startswith(("http://", "https://")):
        return None
    variants = [clean]
    decoded = unquote(clean)
    if decoded != clean:
        variants.append(decoded)

    if not any(Path(v).suffix.lower() in IMG_EXTS for v in variants):
        return None

    vault_resolved = vault.resolve()

    for v in variants:
        norm = v.replace("\\", "/")
        if norm.startswith("/") or Path(norm).is_absolute():
            continue

        candidates: list[Path | None] = [
            md_path.parent / norm,
            vault / norm,
        ]
        # Fallback for notes moved across folder depths (e.g. Clippings/X/foo.md -> Star/foo.md
        # where ../../Attachments/... no longer resolves from Star/).
        m_att = _ATTACHMENTS_REL_RE.search(norm)
        if m_att:
            att_sub = m_att.group(1).lstrip("/")
            candidates.append(vault / "Attachments" / att_sub)
            att_rel = f"Attachments/{att_sub}"
            candidates.append(img_idx.get(att_rel))
            candidates.append(img_idx.get(att_rel.lower()))

        if ".." not in Path(norm).parts:
            candidates.extend(
                [
                    img_idx.get(norm),
                    img_idx.get(norm.lower()),
                    img_idx.get(Path(norm).name),
                    img_idx.get(Path(norm).name.lower()),
                ]
            )

        for cand in candidates:
            if cand is None:
                continue
            try:
                resolved = cand.resolve()
                resolved.relative_to(vault_resolved)
            except (OSError, ValueError):
                continue
            if resolved.exists() and resolved.is_file():
                return resolved
    return None


def get_image_dimensions(img_path: Path) -> tuple[int, int] | None:
    """Return (width, height) in pixels using PyMuPDF, or None if unreadable."""
    try:
        pix = pymupdf.Pixmap(str(img_path))
        return int(pix.width), int(pix.height)
    except Exception:
        pass
    try:
        with pymupdf.open(str(img_path)) as doc:
            if len(doc) == 0:
                return None
            rect = doc[0].rect
            return int(round(rect.width)), int(round(rect.height))
    except Exception:
        return None


def filter_images_local(
    images: list[tuple[str, Path]],
    min_side: int = MIN_IMAGE_SIDE,
    min_bytes: int = MIN_IMAGE_BYTES,
) -> list[tuple[str, Path, float]]:
    """Filter images locally by existence, extension, file size, and minimum pixel dimensions."""
    kept: list[tuple[str, Path, float]] = []
    for ref, path in images:
        if not path.exists() or not path.is_file():
            continue
        if path.suffix.lower() not in IMG_EXTS:
            continue
        try:
            if path.stat().st_size < min_bytes:
                continue
        except OSError:
            continue
        dims = get_image_dimensions(path)
        if dims is None:
            continue
        w, h = dims
        if w < min_side or h < min_side:
            continue
        kept.append((ref, path, 1.0))
    return kept


def extract_note_images(
    md_path: Path, vault: Path, img_idx: dict[str, Path]
) -> tuple[str, bool, bool, list[tuple[str, Path]]]:
    """
    Inspect a single markdown note inside `Star/`.
    Returns `(title, is_promoted, already_enriched, resolved_images)`.
    All notes in `Star/` are treated as promoted regardless of frontmatter `star` property.
    """
    raw = md_path.read_text(encoding="utf-8", errors="ignore")
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or md_path.stem).strip()

    already = _parse_bool_flag(meta.get("loom_img_enriched")) is True
    if "> [!abstract]- Loom 视觉解析" in body:
        already = True

    if already:
        return title, True, True, []

    wikilinks = re.findall(r"!\[\[([^\]|#]+)", body)
    mdlinks = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)
    seen: set[Path] = set()
    resolved: list[tuple[str, Path]] = []
    for ref in wikilinks + mdlinks:
        p = resolve_image_path(ref, md_path, vault, img_idx)
        if p is not None and p not in seen:
            seen.add(p)
            resolved.append((ref.strip(), p))

    return title, True, False, resolved


def scan_pending_notes(
    star_root: Path = STAR_ROOT,
    vault_root: Path = VAULT_ROOT,
    limit: int = 0,
    min_side: int = MIN_IMAGE_SIDE,
    clippings_root: Path | None = None,
) -> dict[str, Any]:
    """Scan `star_root` (Obsidian `Star/`) for notes with valid unenriched local images."""
    scan_root = clippings_root if clippings_root is not None else star_root
    img_idx = build_image_index(vault_root)
    pending: list[dict[str, Any]] = []
    skipped_unpromoted = 0
    skipped_already = 0
    skipped_no_images = 0

    all_mds = (
        sorted(
            p
            for p in scan_root.rglob("*.md")
            if not any(part.startswith(".") for part in p.relative_to(scan_root).parts)
        )
        if scan_root.exists()
        else []
    )

    for md in all_mds:
        title, _promoted, already, imgs = extract_note_images(md, vault_root, img_idx)
        if already:
            skipped_already += 1
            continue

        valid_imgs = [(ref, p) for ref, p, _ in filter_images_local(imgs, min_side=min_side)] if min_side > 0 else imgs
        if not valid_imgs:
            skipped_no_images += 1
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
                "images": [
                    {
                        "ref": ref,
                        "path": str(img_path),
                        "filename": img_path.name,
                    }
                    for ref, img_path in valid_imgs
                ],
            }
        )
        if limit > 0 and len(pending) >= limit:
            break

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "vault_root": str(vault_root),
        "star_root": str(scan_root),
        "total_scanned": len(all_mds),
        "skipped_unpromoted": skipped_unpromoted,
        "skipped_already": skipped_already,
        "skipped_no_images": skipped_no_images,
        "pending_count": len(pending),
        "pending_images": sum(len(item["images"]) for item in pending),
        "pending": pending,
    }


def export_pending_json(
    out_path: Path,
    star_root: Path = STAR_ROOT,
    vault_root: Path = VAULT_ROOT,
    limit: int = 0,
    min_side: int = MIN_IMAGE_SIDE,
    clippings_root: Path | None = None,
) -> dict[str, Any]:
    """Export pending `Star/` notes & valid local image paths to JSON for Agent visual parsing."""
    payload = scan_pending_notes(
        star_root=star_root,
        vault_root=vault_root,
        limit=limit,
        min_side=min_side,
        clippings_root=clippings_root,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def update_markdown_with_enrichment(md_path: Path, visual_lines: list[str], kept_count: int) -> bool:
    """Safely mark `loom_img_enriched: true` in frontmatter and append collapsed Callout."""
    raw = md_path.read_text(encoding="utf-8", errors="ignore")
    original = raw

    # 1. Mark frontmatter surgically without reformatting existing YAML
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            fm = raw[:end_idx]
            if not re.search(r"^\s*loom_img_enriched\s*:", fm, re.M):
                raw = fm + "\nloom_img_enriched: true" + raw[end_idx:]
            else:
                raw = re.sub(
                    r"^(\s*loom_img_enriched\s*:\s*).*$",
                    r"\1true",
                    fm,
                    flags=re.M,
                ) + raw[end_idx:]
    else:
        raw = "---\nloom_img_enriched: true\n---\n\n" + raw

    # 2. Append collapsed Obsidian Callout if visual notes were extracted
    cleaned_lines = [ln.strip() for ln in visual_lines if isinstance(ln, str) and ln.strip()]
    if cleaned_lines and "> [!abstract]- Loom 视觉解析" not in raw:
        count = kept_count if kept_count > 0 else len(cleaned_lines)
        callout_lines = [f"> [!abstract]- Loom 视觉解析（共 {count} 张干货图）"]
        for ln in cleaned_lines:
            callout_lines.append(f"> {ln}")
        raw = raw.rstrip() + "\n\n" + "\n".join(callout_lines) + "\n"

    if raw != original:
        md_path.write_text(raw, encoding="utf-8")
        return True
    return False


def _normalize_apply_entries(data: Any, vault_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict) and isinstance(data.get("items"), list):
        raw_items = data["items"]
    elif isinstance(data, dict):
        raw_items = []
        for k, v in data.items():
            if isinstance(v, list):
                raw_items.append({"note_path": k, "visual_lines": v})
            elif isinstance(v, dict):
                item = dict(v)
                item.setdefault("note_path", k)
                raw_items.append(item)
    else:
        raise ValueError("Unsupported apply JSON format: expected list or dict")

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_path = item.get("note_path") or item.get("path")
        rel_path = item.get("rel_path")
        if raw_path:
            md_path = Path(str(raw_path)).expanduser()
        elif rel_path:
            md_path = vault_root / str(rel_path)
        else:
            continue
        visual_lines = item.get("visual_lines") or item.get("lines") or []
        if isinstance(visual_lines, str):
            visual_lines = [ln for ln in visual_lines.splitlines() if ln.strip()]
        kept_count = item.get("kept_count")
        if not isinstance(kept_count, int):
            kept_count = len([ln for ln in visual_lines if isinstance(ln, str) and ln.strip()])
        entries.append(
            {
                "md_path": md_path,
                "visual_lines": list(visual_lines),
                "kept_count": kept_count,
            }
        )
    return entries


def apply_enrichment_json(
    json_path: Path,
    vault_root: Path = VAULT_ROOT,
    star_root: Path | None = None,
    sync_rag: bool = True,
) -> dict[str, Any]:
    """Apply Agent-generated visual enrichment JSON back to Obsidian `Star/` notes."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    entries = _normalize_apply_entries(data, vault_root)
    effective_star_root = star_root if star_root is not None else (vault_root / "Star")

    stats: dict[str, Any] = {
        "total_items": len(entries),
        "notes_updated": 0,
        "notes_enriched_with_callout": 0,
        "notes_marked_empty": 0,
        "skipped_missing": 0,
        "skipped_unpromoted": 0,
        "rag": None,
    }

    for entry in entries:
        md_path: Path = entry["md_path"]
        if not md_path.exists():
            stats["skipped_missing"] += 1
            print(f"  [WARN] Note not found, skipping: {md_path}")
            continue

        if not is_in_star_folder(md_path, effective_star_root):
            stats["skipped_unpromoted"] += 1
            print(f"  [SKIP] Note is outside Star/ folder: {md_path.name}")
            continue

        visual_lines = [ln.strip() for ln in entry["visual_lines"] if isinstance(ln, str) and ln.strip()]
        changed = update_markdown_with_enrichment(md_path, visual_lines, entry["kept_count"])
        if changed:
            stats["notes_updated"] += 1
            if visual_lines:
                stats["notes_enriched_with_callout"] += 1
            else:
                stats["notes_marked_empty"] += 1

    if sync_rag and stats["notes_enriched_with_callout"] > 0:
        print("=== Running Incremental Loom RAG Sync ===")
        if str(RAG_DIR) not in sys.path:
            sys.path.insert(0, str(RAG_DIR))
        from rag_engine import ObsidianRAG

        rag = ObsidianRAG()
        rag_res = rag.sync(force=False)
        stats["rag"] = rag_res
        print(
            f"  [RAG] docs={rag_res['total_docs']} | chunks={rag_res['total_chunks']} | "
            f"updated={rag_res['updated']} | new_chunks={rag_res['new_chunks_embedded']} ({rag_res['elapsed_sec']}s)"
        )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Loom Star/-folder two-stage image enrichment (for Antigravity Agent, zero Vision API)"
    )
    parser.add_argument(
        "--export-pending",
        type=Path,
        default=None,
        help="Export pending Obsidian Star/ notes and local image paths to JSON",
    )
    parser.add_argument(
        "--apply-json",
        type=Path,
        default=None,
        help="Apply Agent-transcribed visual notes from JSON back into Obsidian Star/ notes",
    )
    parser.add_argument("--root", type=Path, default=None, help="Star directory to scan (default: <vault>/Star)")
    parser.add_argument("--vault", type=Path, default=VAULT_ROOT, help="Obsidian vault root directory")
    parser.add_argument("--limit", type=int, default=0, help="Max pending notes to export (0 = all)")
    parser.add_argument(
        "--min-side",
        type=int,
        default=MIN_IMAGE_SIDE,
        help=f"Minimum width and height in pixels for local image filter (default: {MIN_IMAGE_SIDE})",
    )
    parser.add_argument("--dry-run", action="store_true", help="Scan & report pending Star/ notes only")
    parser.add_argument("--no-sync", action="store_true", help="Skip loom-rag incremental sync after --apply-json")
    args = parser.parse_args()

    if args.export_pending and args.apply_json:
        raise SystemExit("Please specify either --export-pending or --apply-json, not both.")

    star_root = args.root if args.root is not None else (args.vault / "Star")

    if args.apply_json:
        print("=== Loom Image Enrichment (Apply Agent Results) ===")
        stats = apply_enrichment_json(
            args.apply_json.expanduser(),
            vault_root=args.vault,
            star_root=star_root,
            sync_rag=not args.no_sync,
        )
        print(
            f"  Applied: updated={stats['notes_updated']} "
            f"(with_callout={stats['notes_enriched_with_callout']}, empty_marked={stats['notes_marked_empty']}, "
            f"skipped_unpromoted={stats['skipped_unpromoted']}, skipped_missing={stats['skipped_missing']})"
        )
        return

    if args.export_pending and not args.dry_run:
        print("=== Loom Image Enrichment (Export Pending Star/ Notes) ===")
        payload = export_pending_json(
            args.export_pending.expanduser(),
            star_root=star_root,
            vault_root=args.vault,
            limit=args.limit,
            min_side=args.min_side,
        )
        print(
            f"  Exported {payload['pending_count']} Star/ notes ({payload['pending_images']} images) -> {args.export_pending}\n"
            f"  Skipped: already_enriched={payload['skipped_already']}, no_images={payload['skipped_no_images']}"
        )
        return

    print("=== Loom Image Enrichment (Scan Star/ Notes Only · Zero Vision API) ===")
    payload = scan_pending_notes(
        star_root=star_root,
        vault_root=args.vault,
        limit=args.limit,
        min_side=args.min_side,
    )
    print(
        f"  Pending Star/ notes: {payload['pending_count']} ({payload['pending_images']} images)\n"
        f"  Skipped: already_enriched={payload['skipped_already']}, no_images={payload['skipped_no_images']}"
    )


if __name__ == "__main__":
    main()
