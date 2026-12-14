#!/usr/bin/env python3
"""
Idempotent cleanup & migration script for Obsidian Clippings/:
1. Removes `priority:` from frontmatter of all Markdown notes under Clippings/
   (X/, Xiaohongshu/, Web/, Others/, etc.), strictly preserving all other
   frontmatter fields (`read`, `star`, `category`, `published`, `saved`, `url`,
   `author`, `tweet_id`, `cover`, etc.) and never writing `status` or `summary`.
2. Restores deterministic soft-truncated titles for untitled tweets (`source: x`)
   under Clippings/X/ using `x_likes_apply.soft_truncate_title` and
   `x_likes_apply.sanitize_filename` (while preserving original author titles
   for `source: x-article` notes and host tweets linked to a local `x-article`),
   safely renames `.md` files with collision & macOS case-insensitivity handling,
   and updates any wikilinks across the entire Obsidian vault pointing to renamed
   `Clippings/X/` notes.

Usage:
  python3 scripts/clean_clippings_priority_and_x_titles.py --dry-run --sample 20
  python3 scripts/clean_clippings_priority_and_x_titles.py
"""
from __future__ import annotations

import argparse
import html as html_lib
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import x_likes_apply as xla  # noqa: E402

DEFAULT_VAULT_ROOT = xla.VAULT_ROOT
DEFAULT_CLIPPINGS_ROOT = DEFAULT_VAULT_ROOT / "Clippings"

_FM_RE = re.compile(r"^---\n(.*?)\n---(\n.*|$)", re.S)
_H1_RE = re.compile(r"^# [^\n]*$", re.M)
_ORIG_CALLOUT_RE = re.compile(r"^>\s*\[!note\]-\s*查看原文[^\n]*\n((?:>[^\n]*(?:\n|$))*)", re.M)
_ARTICLE_CARD_RE = re.compile(r"^>\s*\[!abstract\]\s*X 长文\s*·\s*(.+)$", re.M)
_QUOTE_CALLOUT_RE = re.compile(r"^>\s*\[!quote\]\s*引用推文[^\n]*\n((?:>[^\n]*(?:\n|$))*)", re.M)
_WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")


def _iter_md_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    files: list[Path] = []
    for p in sorted(root.rglob("*.md")):
        rel_parts = p.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        files.append(p)
    return files


def _unescape_yaml_scalar(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def _parse_fm_scalars(fm_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in fm_text.split("\n"):
        if ln.startswith((" ", "\t")) or not ln.strip():
            continue
        m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", ln)
        if m:
            out[m.group(1)] = _unescape_yaml_scalar(m.group(2))
    return out


def remove_priority_from_frontmatter(fm_text: str) -> tuple[str, bool]:
    """Losslessly remove top-level `priority:` line(s) from frontmatter text."""
    lines = fm_text.split("\n")
    new_lines: list[str] = []
    removed = False
    skip_indented = False
    for ln in lines:
        if skip_indented:
            if ln.startswith((" ", "\t")):
                continue
            skip_indented = False
        if not ln.startswith((" ", "\t")):
            m = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", ln)
            if m and m.group(1) == "priority":
                removed = True
                if not m.group(2).strip():
                    skip_indented = True
                continue
        new_lines.append(ln)
    return "\n".join(new_lines), removed


def replace_title_in_frontmatter(fm_text: str, new_title: str) -> tuple[str, bool]:
    """Update top-level `title:` line in frontmatter losslessly."""
    lines = fm_text.split("\n")
    quoted = xla.yaml_quote(new_title)
    target_line = f"title: {quoted}"
    changed = False
    found = False
    new_lines: list[str] = []
    for ln in lines:
        if not ln.startswith((" ", "\t")) and re.match(r"^title\s*:", ln):
            found = True
            if ln != target_line:
                changed = True
            new_lines.append(target_line)
        else:
            new_lines.append(ln)
    if not found:
        new_lines.insert(0, target_line)
        changed = True
    return "\n".join(new_lines), changed


def replace_first_h1(body: str, new_title: str) -> tuple[str, bool]:
    """Replace the first top-level `# ...` heading in body."""
    m = _H1_RE.search(body)
    if not m:
        return body, False
    replacement = f"# {new_title}"
    if m.group(0) == replacement:
        return body, False
    updated = body[: m.start()] + replacement + body[m.end() :]
    return updated, True


def _extract_body_components(body: str) -> dict[str, str | None]:
    """Extract main tweet text, original text callout, local x-article link stem, and quote text."""
    lines = body.splitlines()
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith("# "):
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and lines[i].startswith("> **作者**"):
        i += 1
    rest = "\n".join(lines[i:]).strip()

    # 1. Local linked X-Article wikilink inside `> [!abstract] X 长文 · [[...]]`
    linked_article_stem: str | None = None
    m_art = _ARTICLE_CARD_RE.search(rest)
    if m_art:
        raw_card = m_art.group(1).strip()
        if raw_card.startswith("[[") and raw_card.endswith("]]"):
            inner = raw_card[2:-2]
            target_part = inner.split("|", 1)[0].strip()
            target_part = target_part.split("#", 1)[0].strip()
            if target_part:
                linked_article_stem = target_part.split("/")[-1]

    # 2. Original text inside `> [!note]- 查看原文` (stop at `【引用】` from legacy Echo migrations)
    orig_text: str | None = None
    orig_quote_text: str | None = None
    m_orig = _ORIG_CALLOUT_RE.search(rest)
    if m_orig:
        main_orig_lines: list[str] = []
        quote_orig_lines: list[str] = []
        in_embedded_quote = False
        for ln in m_orig.group(1).splitlines():
            s = re.sub(r"^>\s?", "", ln)
            if not in_embedded_quote and s.startswith("【引用】"):
                in_embedded_quote = True
                continue
            if in_embedded_quote:
                qs = re.sub(r"^>\s?", "", s)
                if qs.startswith("![[") or qs.startswith("<video ") or qs.startswith("[查看引用原推]"):
                    continue
                quote_orig_lines.append(qs)
            else:
                s = re.sub(r"^\\(#{1,6})\s+", r"\1 ", s)
                main_orig_lines.append(s)
        orig_text = "\n".join(main_orig_lines).strip()
        if quote_orig_lines:
            orig_quote_text = "\n".join(quote_orig_lines).strip()

    # 3. Main body text (before first callout / media / hr / subheading)
    main_lines: list[str] = []
    for ln in rest.splitlines():
        st = ln.strip()
        if (
            st.startswith("> [!")
            or st.startswith("![[")
            or st.startswith("<video ")
            or st.startswith("---")
            or st.startswith("## ")
        ):
            break
        main_lines.append(ln)
    main_text = "\n".join(main_lines).strip()

    # 4. Quote callout text (fallback for pure quote-RT tweets)
    quote_text: str | None = orig_quote_text
    if not quote_text:
        m_q = _QUOTE_CALLOUT_RE.search(rest)
        if m_q:
            qlines: list[str] = []
            for ln in m_q.group(1).splitlines():
                s = re.sub(r"^>\s?", "", ln)
                if s.startswith("![[") or s.startswith("<video ") or s.startswith("[查看引用原推]"):
                    continue
                qlines.append(s)
            quote_text = "\n".join(qlines).strip()

    return {
        "main_text": main_text,
        "orig_text": orig_text,
        "linked_article_stem": linked_article_stem,
        "quote_text": quote_text,
    }


def derive_existing_tweet_title(
    body: str,
    tweet_id: str,
    article_titles_by_stem: dict[str, str],
) -> str:
    """
    Derive deterministic title for an existing `source: x` note, matching
    `x_likes_apply.write_tweet` and `x_likes_apply.derive_tweet_title`:
      1. If linked to a local `source: x-article` note, preserve that article's original title.
      2. Otherwise, run `x_likes_apply.soft_truncate_title` on the original tweet text
         (from `> [!note]- 查看原文` when present, else main tweet text).
      3. Fallback to `soft_truncate_title` on quote tweet text.
      4. Final fallback: `X 推文 {tid[-6:]}` (or `X 推文`).
    """
    parts = _extract_body_components(body)
    linked_stem = parts["linked_article_stem"]
    if linked_stem and linked_stem in article_titles_by_stem:
        art_title = html_lib.unescape(article_titles_by_stem[linked_stem]).strip()
        if art_title:
            return art_title

    orig_text = parts["orig_text"]
    effective_text = orig_text if orig_text is not None else (parts["main_text"] or "")
    title = xla.soft_truncate_title(effective_text)
    if title:
        return title

    # If orig_text was empty/URL-only (e.g. legacy migration quirk), try main_text only if it's not a bare URL
    if orig_text is not None and parts["main_text"]:
        # Still prefer quote_text over translated main_text if orig_text was purely a quote-RT
        pass

    if parts["quote_text"]:
        q_title = xla.soft_truncate_title(parts["quote_text"])
        if q_title:
            return q_title

    tid = str(tweet_id or "").strip()
    return f"X 推文 {tid[-6:]}" if tid else "X 推文"


def _allocate_target_path(
    x_dir: Path,
    base_stem: str,
    tid: str,
    reserved_lower: set[str],
) -> Path:
    """Pick a collision-free target path matching `x_likes_apply.unique_out_path` semantics."""
    candidates = [
        f"{base_stem}.md",
        f"{base_stem} ({tid[-5:]}).md" if tid else f"{base_stem} (2).md",
        f"{base_stem} ({tid}).md" if tid else f"{base_stem} (3).md",
    ]
    for name in candidates:
        if name.lower() not in reserved_lower:
            reserved_lower.add(name.lower())
            return x_dir / name
    idx = 2
    while True:
        name = f"{base_stem} ({tid}-{idx}).md" if tid else f"{base_stem} ({idx}).md"
        if name.lower() not in reserved_lower:
            reserved_lower.add(name.lower())
            return x_dir / name
        idx += 1


def update_vault_wikilinks(
    vault_root: Path,
    rename_map: dict[str, str],
    dry_run: bool = False,
) -> dict[str, int]:
    """Update `[[Clippings/X/old_stem...]]` and `[[old_stem...]]` across all vault Markdown notes."""
    if not rename_map:
        return {"files_updated": 0, "links_updated": 0}

    files_updated = 0
    links_updated = 0

    for md_path in _iter_md_files(vault_root):
        try:
            raw = md_path.read_text(encoding="utf-8")
        except Exception:
            continue

        file_link_changes = 0

        def _repl(m: re.Match[str]) -> str:
            nonlocal file_link_changes
            inner = m.group(1)
            alias = ""
            target_and_sub = inner
            if "|" in inner:
                target_and_sub, alias_part = inner.split("|", 1)
                alias = "|" + alias_part
            sub = ""
            target = target_and_sub
            if "#" in target_and_sub:
                target, sub_part = target_and_sub.split("#", 1)
                sub = "#" + sub_part

            target_stripped = target.strip()
            if target_stripped.startswith("Clippings/X/"):
                stem = target_stripped[len("Clippings/X/") :]
                if stem in rename_map:
                    file_link_changes += 1
                    return f"[[Clippings/X/{rename_map[stem]}{sub}{alias}]]"
            elif target_stripped in rename_map:
                file_link_changes += 1
                return f"[[{rename_map[target_stripped]}{sub}{alias}]]"
            return m.group(0)

        new_raw = _WIKILINK_RE.sub(_repl, raw)
        if file_link_changes > 0 and new_raw != raw:
            files_updated += 1
            links_updated += file_link_changes
            if not dry_run:
                md_path.write_text(new_raw, encoding="utf-8")

    return {"files_updated": files_updated, "links_updated": links_updated}


def run_migration(
    clippings_root: Path = DEFAULT_CLIPPINGS_ROOT,
    vault_root: Path = DEFAULT_VAULT_ROOT,
    dry_run: bool = False,
    sample: int = 0,
) -> dict[str, Any]:
    """
    Execute the full idempotent migration:
      - Pass 1: Remove `priority:` from all Markdown notes in `clippings_root`.
      - Pass 2: For `source: x` notes in `clippings_root / "X"`, derive deterministic
        titles, update frontmatter `title:` & `# H1`, and plan/execute safe renames.
      - Pass 3: Update wikilinks across `vault_root` for any renamed `Clippings/X/` notes.
    """
    stats: dict[str, Any] = {
        "total_scanned": 0,
        "priority_removed": 0,
        "priority_removed_by_dir": Counter(),
        "x_articles_preserved": 0,
        "x_tweets_scanned": 0,
        "x_titles_updated": 0,
        "x_files_renamed": 0,
        "wikilink_files_updated": 0,
        "wikilinks_updated": 0,
        "sample_renames": [],
    }

    x_dir = clippings_root / "X"

    # Pre-index all `source: x-article` notes in Clippings/X/
    article_titles_by_stem: dict[str, str] = {}
    reserved_x_lower: set[str] = set()
    x_source_notes: list[dict[str, Any]] = []

    all_clipping_files = _iter_md_files(clippings_root)
    stats["total_scanned"] = len(all_clipping_files)

    # First scan: handle priority removal for non-X and x-article notes, and collect x notes
    for p in all_clipping_files:
        raw = p.read_text(encoding="utf-8")
        newline = "\r\n" if "\r\n" in raw else "\n"
        norm = raw.replace("\r\n", "\n")

        rel = p.relative_to(clippings_root)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        in_x_root = p.parent == x_dir

        m = _FM_RE.match(norm)
        if not m:
            if in_x_root:
                reserved_x_lower.add(p.name.lower())
            continue

        fm_text, rest = m.group(1), m.group(2)
        scalars = _parse_fm_scalars(fm_text)
        source = scalars.get("source", "").strip().lower()

        new_fm, removed_prio = remove_priority_from_frontmatter(fm_text)
        if removed_prio:
            stats["priority_removed"] += 1
            stats["priority_removed_by_dir"][top_dir] += 1

        if in_x_root and source == "x-article":
            stats["x_articles_preserved"] += 1
            reserved_x_lower.add(p.name.lower())
            if scalars.get("title"):
                article_titles_by_stem[p.stem] = scalars["title"]
            if removed_prio and not dry_run:
                out_text = f"---\n{new_fm}\n---{rest}".replace("\n", newline)
                p.write_text(out_text, encoding="utf-8")
            continue

        if in_x_root and source == "x":
            stats["x_tweets_scanned"] += 1
            x_source_notes.append(
                {
                    "path": p,
                    "newline": newline,
                    "fm_text": new_fm,
                    "rest": rest,
                    "scalars": scalars,
                    "removed_prio": removed_prio,
                    "orig_raw": raw,
                }
            )
            continue

        # All other Clippings notes (Xiaohongshu, Others, Web, root, etc.)
        if in_x_root:
            reserved_x_lower.add(p.name.lower())
        if removed_prio and not dry_run:
            out_text = f"---\n{new_fm}\n---{rest}".replace("\n", newline)
            p.write_text(out_text, encoding="utf-8")

    # Sort x_source_notes deterministically by (published/saved, tweet_id, filename)
    # so collision suffix allocation is 100% deterministic across runs.
    x_source_notes.sort(
        key=lambda item: (
            item["scalars"].get("published") or item["scalars"].get("saved") or "",
            item["scalars"].get("tweet_id") or "",
            item["path"].name,
        )
    )

    # First pass over x_source_notes: derive titles & desired base_stems.
    # Reserve notes whose desired filename already matches their current filename first,
    # so idempotent re-runs never shuffle collision suffixes!
    for item in x_source_notes:
        scalars = item["scalars"]
        tid = scalars.get("tweet_id", "").strip()
        date_prefix = (scalars.get("published") or scalars.get("saved") or "").strip()
        new_title = derive_existing_tweet_title(item["rest"], tid, article_titles_by_stem)
        item["new_title"] = new_title
        safe_title = xla.sanitize_filename(new_title, 64)
        base_stem = f"{date_prefix} - {safe_title}" if date_prefix else safe_title
        item["base_stem"] = base_stem

        # Check if current filename is already valid for this base_stem + tid
        cur_name = item["path"].name
        valid_self_names = {
            f"{base_stem}.md",
            f"{base_stem} ({tid[-5:]}).md" if tid else "",
            f"{base_stem} ({tid}).md" if tid else "",
        }
        item["already_valid_name"] = cur_name in valid_self_names

    # Reserve exact matches first (priority to unsuffixed exact matches, then suffixed valid matches)
    for item in x_source_notes:
        if item["path"].name == f"{item['base_stem']}.md":
            key = item["path"].name.lower()
            if key not in reserved_x_lower:
                reserved_x_lower.add(key)
                item["target_path"] = item["path"]

    for item in x_source_notes:
        if "target_path" in item:
            continue
        if item["already_valid_name"]:
            # If the unsuffixed name is free, prefer upgrading to unsuffixed; else keep current valid suffixed name
            unsuffixed = f"{item['base_stem']}.md"
            if unsuffixed.lower() not in reserved_x_lower:
                reserved_x_lower.add(unsuffixed.lower())
                item["target_path"] = x_dir / unsuffixed
            else:
                key = item["path"].name.lower()
                if key not in reserved_x_lower:
                    reserved_x_lower.add(key)
                    item["target_path"] = item["path"]

    # Allocate targets for remaining notes
    for item in x_source_notes:
        if "target_path" in item:
            continue
        tid = item["scalars"].get("tweet_id", "").strip()
        item["target_path"] = _allocate_target_path(x_dir, item["base_stem"], tid, reserved_x_lower)

    # Apply content updates and collect renames
    renames: list[tuple[Path, Path]] = []
    rename_map: dict[str, str] = {}

    for item in x_source_notes:
        p: Path = item["path"]
        target_path: Path = item["target_path"]
        new_title: str = item["new_title"]
        old_title = item["scalars"].get("title", "")

        fm_updated, title_fm_changed = replace_title_in_frontmatter(item["fm_text"], new_title)
        body_updated, title_h1_changed = replace_first_h1(item["rest"], new_title)

        if title_fm_changed or title_h1_changed:
            stats["x_titles_updated"] += 1

        content_changed = item["removed_prio"] or title_fm_changed or title_h1_changed
        if content_changed and not dry_run:
            out_text = f"---\n{fm_updated}\n---{body_updated}".replace("\n", item["newline"])
            p.write_text(out_text, encoding="utf-8")

        if target_path != p:
            stats["x_files_renamed"] += 1
            renames.append((p, target_path))
            rename_map[p.stem] = target_path.stem
            if sample > 0 and len(stats["sample_renames"]) < sample:
                stats["sample_renames"].append(
                    {
                        "old_name": p.name,
                        "new_name": target_path.name,
                        "old_title": old_title,
                        "new_title": new_title,
                    }
                )

    # Safe 2-phase rename to handle cycles and macOS case-insensitive APFS collisions
    if renames and not dry_run:
        staged: list[tuple[Path, Path]] = []
        run_tag = uuid.uuid4().hex[:8]
        for idx, (src, dst) in enumerate(renames):
            tmp_path = src.with_name(f".__loom_rename_{run_tag}_{idx}.tmp.md")
            src.rename(tmp_path)
            staged.append((tmp_path, dst))
        for tmp_path, dst in staged:
            tmp_path.rename(dst)

    # Update wikilinks across entire vault
    wl_stats = update_vault_wikilinks(vault_root, rename_map, dry_run=dry_run)
    stats["wikilink_files_updated"] = wl_stats["files_updated"]
    stats["wikilinks_updated"] = wl_stats["links_updated"]
    stats["priority_removed_by_dir"] = dict(stats["priority_removed_by_dir"])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="清理 Clippings/ 存量笔记的 priority 字段，并恢复 Clippings/X/ 无标题推文的确定性软截断标题"
    )
    parser.add_argument("--clippings-root", type=Path, default=DEFAULT_CLIPPINGS_ROOT)
    parser.add_argument("--vault-root", type=Path, default=DEFAULT_VAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="仅预览变更，不写入磁盘")
    parser.add_argument("--sample", type=int, default=20, help="打印前 N 条重命名样本")
    args = parser.parse_args()

    stats = run_migration(
        clippings_root=args.clippings_root,
        vault_root=args.vault_root,
        dry_run=args.dry_run,
        sample=args.sample,
    )

    mode = "DRY-RUN" if args.dry_run else "APPLIED"
    print(f"=== Clippings Cleanup & X Title Restore ({mode}) ===")
    print(f"  Total Markdown notes scanned : {stats['total_scanned']}")
    print(f"  priority removed             : {stats['priority_removed']} ({stats['priority_removed_by_dir']})")
    print(f"  X-Article preserved          : {stats['x_articles_preserved']}")
    print(f"  X tweets scanned             : {stats['x_tweets_scanned']}")
    print(f"  X titles updated             : {stats['x_titles_updated']}")
    print(f"  X files renamed              : {stats['x_files_renamed']}")
    print(f"  Vault wikilinks updated      : {stats['wikilinks_updated']} (across {stats['wikilink_files_updated']} files)")

    if stats["sample_renames"]:
        print(f"\n--- Sample renames (first {len(stats['sample_renames'])}) ---")
        for s in stats["sample_renames"]:
            print(f"  OLD: {s['old_name']}")
            print(f"  NEW: {s['new_name']}")
            print()


if __name__ == "__main__":
    main()
