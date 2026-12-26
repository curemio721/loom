#!/usr/bin/env python3
"""
Loom RAG MCP Server exposing Obsidian Star/ + iCloud Loom Raw Hybrid RAG (Strictly Read-Only on Vault).
"""
import json
from typing import Optional
from mcp.server.mcpserver import MCPServer
from rag_engine import DEFAULT_CONFIG_PATH, ObsidianRAG

mcp = MCPServer("loom-rag")
_rag: Optional[ObsidianRAG] = None
_cfg_mtime_ns: int = -1


def get_rag() -> ObsidianRAG:
    """Return ObsidianRAG instance, hot-reloading automatically if config.json changed."""
    global _rag, _cfg_mtime_ns
    try:
        cur_mtime = DEFAULT_CONFIG_PATH.stat().st_mtime_ns if DEFAULT_CONFIG_PATH.exists() else 0
    except OSError:
        cur_mtime = 0
    if _rag is None or cur_mtime != _cfg_mtime_ns:
        _rag = ObsidianRAG()
        _cfg_mtime_ns = cur_mtime
    return _rag


@mcp.tool()
def search_vault(
    query: str,
    top_k: int = 8,
    source: Optional[str] = None,
    category: Optional[str] = None,
    subfolder: Optional[str] = None,
    min_priority: Optional[int] = None,
    status: Optional[str] = None,
    has_video: Optional[bool] = None,
    date_from: Optional[str] = None,
    rerank: bool = False,
    reading_goal: Optional[str] = None,
) -> str:
    """
    Hybrid search (Gemini Embedding 2 + SQLite FTS5 + RRF, with optional Gemini Decision 1 reranking)
    over Loom RAG (iCloud Loom/raw/ + Obsidian Star/).
    Args:
        query: Natural language question or keywords (Chinese or English).
        top_k: Number of results to return (default 8, max 20).
        source: Filter by source: 'pdf', 'youtube', 'bilibili', 'x', 'x-article', 'xiaohongshu', 'wechat', 'web', 'star'.
        category: Filter by category (e.g. 'Agent 与开发实战', '模型原理与科研', '开源项目与好物工具', '量化与投资理财').
        subfolder: Filter by top-level subfolder ('Star' or 'raw').
        min_priority: Minimum priority score (1-10), e.g. 8 for high-priority notes.
        status: Filter by reading status ('unread', 'read', 'skipped').
        has_video: Filter by whether the note contains video (true/false).
        date_from: Filter notes published on or after YYYY-MM-DD.
        rerank: Optional gemini-decision-1 reading-priority reranking (default False; disabled by default).
        reading_goal: Optional explicit reading goal used only when rerank=True (e.g. '入门实操教程优先').
    """
    k = max(1, min(int(top_k), 20))
    res = get_rag().search(
        query=query,
        top_k=k,
        source=source,
        category=category,
        subfolder=subfolder,
        min_priority=min_priority,
        status=status,
        has_video=has_video,
        date_from=date_from,
        rerank=rerank,
        reading_goal=reading_goal,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def read_note(rel_path: str) -> str:
    """
    Read the full markdown content of a note inside Obsidian Star/, Clippings/, or Loom/raw/ (read-only).
    Args:
        rel_path: Relative path under Star/ (e.g. 'Star/2026-12-08 - xxx.md'), Clippings/ (e.g. 'Clippings/X/xxx.md'), raw/, or absolute path.
    """
    res = get_rag().read_note(rel_path)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def list_notes(
    source: Optional[str] = None,
    category: Optional[str] = None,
    subfolder: Optional[str] = None,
    min_priority: Optional[int] = None,
    status: Optional[str] = None,
    has_video: Optional[bool] = None,
    date_from: Optional[str] = None,
    sort_by: str = "published",
    limit: int = 30,
) -> str:
    """
    List and filter indexed notes in Loom RAG (Obsidian Star/ + Loom/raw/) by structured metadata.
    Args:
        sort_by: 'published' (newest first) or 'priority' (highest score first).
        limit: Max notes to return (default 30, max 100).
    """
    res = get_rag().list_notes(
        source=source,
        category=category,
        subfolder=subfolder,
        min_priority=min_priority,
        status=status,
        has_video=has_video,
        date_from=date_from,
        sort_by=sort_by,
        limit=limit,
    )
    return json.dumps({"count": len(res), "notes": res}, ensure_ascii=False, indent=2)


@mcp.tool()
def get_vault_stats() -> str:
    """Return statistics of the indexed Loom RAG knowledge base (Loom/raw/ + Obsidian Star/)."""
    return json.dumps(get_rag().stats(), ensure_ascii=False, indent=2)


@mcp.tool()
def sync_index(force: bool = False) -> str:
    """
    Sync the local RAG index with Loom/raw/ and Obsidian Star/ (auto-detects added, modified, and deleted notes).
    Args:
        force: If true, rebuild the entire index from scratch.
    """
    return json.dumps(get_rag().sync(force=force), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
