#!/usr/bin/env python3
"""
Lightweight on-demand CLI for Loom RAG (Obsidian Star/ + iCloud Loom/raw/).

Uses lazy imports so lightweight commands (stats, list, read, --help) never load
MCP server frameworks, numpy, jieba, yaml, or local embedding models.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

# Ensure sibling rag_engine.py is importable regardless of current working directory
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _emit_error(message: str, as_json: bool) -> int:
    if as_json:
        print(_dump_json({"error": message}))
    else:
        print(f"Error: {message}", file=sys.stderr)
    return 1


def _build_rag(args: argparse.Namespace, *, read_only: bool = False) -> Any:
    import rag_engine

    if getattr(args, "raw_root", None):
        os.environ["LOOM_RAW_ROOT"] = str(args.raw_root)

    kwargs: dict[str, Any] = {"read_only": read_only}
    if getattr(args, "star_root", None):
        kwargs["scope_root"] = Path(args.star_root)
    if getattr(args, "clippings_root", None):
        kwargs["clippings_root"] = Path(args.clippings_root)
    if getattr(args, "db", None):
        kwargs["db_path"] = Path(args.db)

    rag = rag_engine.ObsidianRAG(**kwargs)
    if getattr(args, "raw_root", None):
        rag.raw_root = Path(args.raw_root).expanduser()
    return rag


def _resolve_has_video(args: argparse.Namespace) -> bool | None:
    if getattr(args, "has_video", False):
        return True
    if getattr(args, "no_video", False):
        return False
    return None


def _format_search_text(res: dict[str, Any]) -> str:
    results = res.get("results") or []
    lines = [
        f"Query: {res.get('query', '')}",
        f"Results: {len(results)} (scanned {res.get('total_candidates', 0)} chunks)",
    ]
    if not results:
        lines.append("No matching notes found.")
        return "\n".join(lines)

    for idx, item in enumerate(results, 1):
        meta_parts = [p for p in [item.get("source"), item.get("category"), item.get("published")] if p]
        if item.get("priority"):
            meta_parts.append(f"priority={item['priority']}")
        if item.get("reading_tier_label"):
            meta_parts.append(str(item["reading_tier_label"]))
        meta_str = " | ".join(meta_parts)
        score_str = f"score={item.get('score', 0):.3f} vec={item.get('vector_sim', 0):.4f}"
        if item.get("keyword_rank") is not None:
            score_str += f" fts=#{item['keyword_rank']}"
        lines.append("")
        lines.append(f"[{idx}] {item.get('title', '(untitled)')}")
        lines.append(f"    path: {item.get('rel_path', '')}")
        if meta_str:
            lines.append(f"    meta: {meta_str} ({score_str})")
        else:
            lines.append(f"    meta: {score_str}")
        if item.get("summary"):
            lines.append(f"    summary: {item['summary']}")
        snippet = " ".join(str(item.get("snippet") or "").split())
        if snippet:
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            lines.append(f"    snippet: {snippet}")
    return "\n".join(lines)


def _format_list_text(notes: list[dict[str, Any]]) -> str:
    lines = [f"Notes: {len(notes)}"]
    if not notes:
        lines.append("No notes matched the given filters.")
        return "\n".join(lines)
    for idx, n in enumerate(notes, 1):
        date_str = n.get("published") or "----------"
        src = n.get("source") or "-"
        cat = n.get("category") or "-"
        prio = f" p={n['priority']}" if n.get("priority") else ""
        lines.append(f"{idx:2d}. [{date_str}] ({src}/{cat}{prio}) {n.get('title', '(untitled)')}")
        lines.append(f"    {n.get('rel_path', '')}")
    return "\n".join(lines)


def _format_stats_text(st: dict[str, Any]) -> str:
    lines = [
        f"DB:          {st.get('db_path')} ({st.get('db_size_mb')} MB)",
        f"Model:       {st.get('model')}",
        f"Last Sync:   {st.get('last_sync') or 'never'}",
        f"Docs/Chunks: {st.get('total_docs')} docs / {st.get('total_chunks')} chunks",
        f"Star Root:   {st.get('star_root')}",
        f"Raw Root:    {st.get('raw_root')}",
    ]
    by_source = st.get("by_source") or {}
    if by_source:
        src_str = ", ".join(f"{k}={v}" for k, v in by_source.items())
        lines.append(f"By Source:   {src_str}")
    by_category = st.get("by_category") or {}
    if by_category:
        cat_str = ", ".join(f"{k or '(none)'}={v}" for k, v in by_category.items())
        lines.append(f"By Category: {cat_str}")
    return "\n".join(lines)


def _format_sync_text(res: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Sync complete ({res.get('elapsed_sec')}s) [{res.get('backend')} / {res.get('model')}]",
            f"Docs: {res.get('total_docs')} | Chunks: {res.get('total_chunks')}",
            f"Added: {res.get('added')} | Updated: {res.get('updated')} | Deleted: {res.get('deleted')} | Embedded: {res.get('new_chunks_embedded')}",
        ]
    )


def _cmd_search(args: argparse.Namespace, as_json: bool) -> int:
    read_only = bool(getattr(args, "no_sync", False))
    k = max(1, min(int(args.top_k), 20))
    rag = _build_rag(args, read_only=read_only)
    res = rag.search(
        query=args.query,
        top_k=k,
        source=args.source,
        category=args.category,
        subfolder=args.subfolder,
        min_priority=args.min_priority,
        status=args.status,
        has_video=_resolve_has_video(args),
        date_from=args.date_from,
        auto_sync=not read_only,
        rerank=bool(args.rerank),
        reading_goal=args.reading_goal,
    )
    if as_json:
        print(_dump_json(res))
    else:
        print(_format_search_text(res))
    return 0


def _cmd_read(args: argparse.Namespace, as_json: bool) -> int:
    rag = _build_rag(args, read_only=True)
    res = rag.read_note(args.rel_path)
    if "error" in res:
        return _emit_error(str(res["error"]), as_json)
    if as_json:
        print(_dump_json(res))
    else:
        sys.stdout.write(res["content"])
        if res["content"] and not res["content"].endswith("\n"):
            sys.stdout.write("\n")
    return 0


def _cmd_list(args: argparse.Namespace, as_json: bool) -> int:
    read_only = bool(getattr(args, "no_sync", False))
    rag = _build_rag(args, read_only=read_only)
    notes = rag.list_notes(
        source=args.source,
        category=args.category,
        subfolder=args.subfolder,
        min_priority=args.min_priority,
        status=args.status,
        has_video=_resolve_has_video(args),
        date_from=args.date_from,
        sort_by=args.sort_by,
        limit=args.limit,
        auto_sync=not read_only,
    )
    if as_json:
        print(_dump_json({"count": len(notes), "notes": notes}))
    else:
        print(_format_list_text(notes))
    return 0


def _cmd_stats(args: argparse.Namespace, as_json: bool) -> int:
    read_only = bool(getattr(args, "no_sync", False))
    rag = _build_rag(args, read_only=read_only)
    st = rag.stats(auto_sync=not read_only)
    if as_json:
        print(_dump_json(st))
    else:
        print(_format_stats_text(st))
    return 0


def _cmd_sync(args: argparse.Namespace, as_json: bool) -> int:
    rag = _build_rag(args, read_only=False)
    res = rag.sync(force=bool(args.force), batch_size=max(1, int(args.batch_size)))
    if "error" in res:
        return _emit_error(str(res["error"]), as_json)
    if as_json:
        print(_dump_json(res))
    else:
        print(_format_sync_text(res))
    return 0


def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", help="Filter by source (e.g. pdf, youtube, x, x-article, web, star)")
    parser.add_argument("--category", help="Filter by category (e.g. 'Agent 与开发实战', '模型原理与科研')")
    parser.add_argument("--subfolder", help="Filter by top-level subfolder (Star or raw)")
    parser.add_argument("--min-priority", type=int, help="Minimum priority score (1-10)")
    parser.add_argument("--status", help="Filter by reading status (unread, read, skipped)")
    video_group = parser.add_mutually_exclusive_group()
    video_group.add_argument("--has-video", action="store_true", help="Only notes with video")
    video_group.add_argument("--no-video", action="store_true", help="Only notes without video")
    parser.add_argument("--date-from", help="Filter notes published on or after YYYY-MM-DD")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Output structured JSON")
    common.add_argument("--db", default=argparse.SUPPRESS, help="Override SQLite index DB path")
    common.add_argument("--star-root", default=argparse.SUPPRESS, help="Override Obsidian Star/ root path")
    common.add_argument("--clippings-root", default=argparse.SUPPRESS, help="Override Obsidian Clippings/ root path")
    common.add_argument("--raw-root", default=argparse.SUPPRESS, help="Override iCloud Loom/raw/ root path")

    parser = argparse.ArgumentParser(
        prog="loom-rag",
        description="On-demand hybrid RAG CLI for Obsidian Star/ + iCloud Loom/raw/.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser(
        "search",
        aliases=["search_vault"],
        parents=[common],
        help="Hybrid vector + FTS5 search over indexed notes",
    )
    p_search.add_argument("query", help="Natural language query or keywords")
    p_search.add_argument("-k", "--top-k", type=int, default=8, help="Number of results (default: 8, max: 20)")
    _add_filter_args(p_search)
    p_search.add_argument(
        "--rerank",
        action="store_true",
        default=False,
        help="Enable optional gemini-decision-1 reranking (disabled by default)",
    )
    p_search.add_argument("--reading-goal", help="Optional reading goal (used only with --rerank)")
    p_search.add_argument("--no-sync", action="store_true", help="Skip auto-sync and query index DB read-only")
    p_search.set_defaults(handler=_cmd_search)

    p_read = sub.add_parser(
        "read",
        aliases=["read_note"],
        parents=[common],
        help="Read full markdown content of a note (read-only)",
    )
    p_read.add_argument("rel_path", help="Relative path under Star/, Clippings/, raw/, or allowed absolute path")
    p_read.set_defaults(handler=_cmd_read)

    p_list = sub.add_parser(
        "list",
        aliases=["list_notes"],
        parents=[common],
        help="List and filter indexed notes by metadata",
    )
    _add_filter_args(p_list)
    p_list.add_argument("--sort-by", choices=["published", "priority"], default="published", help="Sort order")
    p_list.add_argument("-n", "--limit", type=int, default=30, help="Max notes to return (default: 30, max: 100)")
    p_list.add_argument("--no-sync", action="store_true", help="Skip auto-sync and query index DB read-only")
    p_list.set_defaults(handler=_cmd_list)

    p_stats = sub.add_parser(
        "stats",
        aliases=["get_vault_stats"],
        parents=[common],
        help="Show indexed knowledge base statistics",
    )
    p_stats.add_argument("--no-sync", action="store_true", help="Skip auto-sync and query index DB read-only")
    p_stats.set_defaults(handler=_cmd_stats)

    p_sync = sub.add_parser(
        "sync",
        aliases=["sync_index"],
        parents=[common],
        help="Incrementally sync Star/ and Loom/raw/ into the local SQLite index",
    )
    p_sync.add_argument("--force", action="store_true", help="Rebuild the entire index from scratch")
    p_sync.add_argument("--batch-size", type=int, default=32, help="Embedding batch size (default: 32)")
    p_sync.set_defaults(handler=_cmd_sync)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))
    try:
        return int(args.handler(args, as_json))
    except Exception as exc:
        return _emit_error(str(exc), as_json)


if __name__ == "__main__":
    raise SystemExit(main())
