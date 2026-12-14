#!/usr/bin/env python3
"""
Shared X (Twitter) RichText & DraftJS X-Article -> Obsidian Markdown renderer.

Handles:
- DraftJS `blocks`: unstyled, header-one/two/three/four, blockquote, code-block,
  unordered-list-item, ordered-list-item (per-depth numbering), nested depth, atomic.
- DraftJS `entityMap` (list or dict): MARKDOWN (code blocks, tables, nested lists),
  DIVIDER, MEDIA (ApiImage, ApiVideo, ApiGif + captions), TWEET, LINK, TWEMOJI.
- DraftJS `inlineStyleRanges` (codepoint offsets): Bold, Italic, Code, Strikethrough.
- X `note_tweet.richtext.richtext_tags` (UTF-16 offsets) + HTML unescaping.
"""
from __future__ import annotations

import html as html_lib
import re
from typing import Any, Callable


_STYLE_MARKERS: dict[str, str] = {
    "CODE": "`",
    "ITALIC": "*",
    "BOLD": "**",
    "STRIKETHROUGH": "~~",
}

# Outer-to-inner nesting order; Code is innermost so markdown markers inside code stay literal.
_STYLE_ORDER: tuple[str, ...] = ("STRIKETHROUGH", "BOLD", "ITALIC", "CODE")


def _normalize_style_name(raw: str | None) -> str | None:
    if not raw:
        return None
    up = raw.strip().upper()
    if up in _STYLE_MARKERS:
        return up
    return None


def _utf16_to_py_map(text: str) -> list[int]:
    """Map each UTF-16 code-unit index in `text` to its Python str index."""
    mapping = [0]
    for py_idx, ch in enumerate(text):
        if ord(ch) > 0xFFFF:
            mapping.append(py_idx)
        mapping.append(py_idx + 1)
    return mapping


def _subtract_intervals(
    intervals: list[tuple[int, int]],
    blockers: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Subtract `blockers` intervals from `intervals`."""
    cur = list(intervals)
    for bs, be in blockers:
        nxt: list[tuple[int, int]] = []
        for s, e in cur:
            if e <= bs or be <= s:
                nxt.append((s, e))
            else:
                if s < bs:
                    nxt.append((s, bs))
                if be < e:
                    nxt.append((be, e))
        cur = nxt
    return cur


def _render_styled_text(text: str, styles: list[tuple[int, int, str]]) -> str:
    """Render styled text cleanly, never straddling whitespace boundaries with broken markers."""
    if not text or not styles:
        return text

    # Group lines so styles never cross newlines.
    if "\n" in text:
        out_lines: list[str] = []
        pos = 0
        for line in text.split("\n"):
            end = pos + len(line)
            line_styles = [
                (max(0, s - pos), min(len(line), e - pos), st)
                for s, e, st in styles
                if s < end and e > pos
            ]
            line_styles = [(s, e, st) for s, e, st in line_styles if s < e]
            out_lines.append(_render_styled_text(line, line_styles))
            pos = end + 1
        return "\n".join(out_lines)

    n = len(text)
    # Merge CODE intervals first, then subtract CODE from all other styles so
    # trailing/leading spaces adjacent to inline code are trimmed properly.
    raw_code = sorted((max(0, s), min(n, e)) for s, e, st in styles if st == "CODE" and max(0, s) < min(n, e))
    merged_code: list[tuple[int, int]] = []
    for s, e in raw_code:
        if merged_code and s <= merged_code[-1][1]:
            merged_code[-1] = (merged_code[-1][0], max(merged_code[-1][1], e))
        else:
            merged_code.append((s, e))

    clean_by_style: dict[str, list[tuple[int, int]]] = {st: [] for st in _STYLE_ORDER}
    for st_name in _STYLE_ORDER:
        if st_name == "CODE":
            raw_spans = merged_code
        else:
            raw_spans = [(max(0, s), min(n, e)) for s, e, st in styles if st == st_name and max(0, s) < min(n, e)]
            if merged_code:
                raw_spans = _subtract_intervals(raw_spans, merged_code)
        trimmed: list[tuple[int, int]] = []
        for s, e in raw_spans:
            cs, ce = s, e
            while cs < ce and text[cs].isspace():
                cs += 1
            while ce > cs and text[ce - 1].isspace():
                ce -= 1
            if cs < ce:
                trimmed.append((cs, ce))
        trimmed.sort()
        merged: list[tuple[int, int]] = []
        for s, e in trimmed:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        clean_by_style[st_name] = merged

    if not any(clean_by_style.values()):
        return text

    # Build cut points including every whitespace/non-whitespace boundary.
    pts = {0, n}
    for m_tok in re.finditer(r"\s+|\S+", text):
        pts.add(m_tok.start())
        pts.add(m_tok.end())
    for spans in clean_by_style.values():
        for s, e in spans:
            pts.add(s)
            pts.add(e)
    sorted_pts = sorted(pts)

    seg_active: list[list[str]] = []
    for i in range(len(sorted_pts) - 1):
        a, b = sorted_pts[i], sorted_pts[i + 1]
        active = [
            st
            for st in _STYLE_ORDER
            if any(s <= a and b <= e for s, e in clean_by_style[st])
        ]
        if "CODE" in active:
            active = ["CODE"]
        seg_active.append(active)

    out: list[str] = []
    # Each entry on stack is (style_name, close_marker)
    open_stack: list[tuple[str, str]] = []

    for i in range(len(sorted_pts) - 1):
        a, b = sorted_pts[i], sorted_pts[i + 1]
        seg = text[a:b]
        is_ws = not seg.strip()
        raw_desired = seg_active[i]

        if is_ws:
            # Across whitespace: only keep styles already open that ALSO continue into
            # the next segment (if any), stopping at the first outer style that ends.
            next_active = seg_active[i + 1] if i + 1 < len(seg_active) else []
            desired: list[str] = []
            for st, _ in open_stack:
                if st in raw_desired and st in next_active:
                    desired.append(st)
                else:
                    break
        else:
            desired = raw_desired

        common = 0
        while (
            common < len(open_stack)
            and common < len(desired)
            and open_stack[common][0] == desired[common]
        ):
            common += 1

        closed_star = False
        while len(open_stack) > common:
            st, close_mk = open_stack.pop()
            out.append(close_mk)
            if close_mk.endswith("*"):
                closed_star = True

        # Opening on whitespace is prevented above; when reopening an adjacent
        # `*`-style directly against a closed `*` without intervening whitespace,
        # emit an explicit HTML tag so CommonMark never sees `****`.
        for st in desired[common:]:
            if st == "CODE":
                end_b = b
                j = i + 1
                while j < len(seg_active) and "CODE" in seg_active[j]:
                    end_b = sorted_pts[j + 1]
                    j += 1
                code_body = text[a:end_b]
                runs = [len(m_bt.group(0)) for m_bt in re.finditer(r"`+", code_body)]
                fence = "`" * ((max(runs) + 1) if runs else 1)
                pad = " " if (code_body.startswith("`") or code_body.endswith("`")) else ""
                open_mk = f"{fence}{pad}"
                close_mk = f"{pad}{fence}"
                out.append(open_mk)
                open_stack.append((st, close_mk))
            elif closed_star and st in ("BOLD", "ITALIC"):
                tag = "strong" if st == "BOLD" else "em"
                out.append(f"<{tag}>")
                open_stack.append((st, f"</{tag}>"))
                closed_star = False
            else:
                mk = _STYLE_MARKERS[st]
                out.append(mk)
                open_stack.append((st, mk))
                closed_star = False

        out.append(seg)

    while open_stack:
        _, close_mk = open_stack.pop()
        out.append(close_mk)

    return "".join(out)


def normalize_entity_map(entity_map: Any) -> dict[str, dict[str, Any]]:
    """Normalize DraftJS entityMap (list of {key, value} or dict) into {key_str: entity_value}."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(entity_map, list):
        for item in entity_map:
            if not isinstance(item, dict):
                continue
            k = str(item.get("key", ""))
            v = item.get("value")
            if k and isinstance(v, dict):
                out[k] = v
    elif isinstance(entity_map, dict):
        for k, v in entity_map.items():
            if isinstance(v, dict):
                val = v.get("value") if isinstance(v.get("value"), dict) else v
                out[str(k)] = val
    return out


def index_media_entities(media_entities: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Index article media_entities by media_id and media_key."""
    idx: dict[str, dict[str, Any]] = {}
    for me in media_entities or []:
        if not isinstance(me, dict):
            continue
        mid = str(me.get("media_id") or "")
        mkey = str(me.get("media_key") or "")
        info = me.get("media_info") or {}
        typename = info.get("__typename", "")
        parsed: dict[str, Any] | None = None
        if typename == "ApiImage":
            url = info.get("original_img_url", "")
            if url:
                parsed = {"kind": "image", "url": url, "media_id": mid}
        elif typename in ("ApiVideo", "ApiGif"):
            variants = info.get("variants") or []
            mp4s = [v for v in variants if v.get("content_type") == "video/mp4" and v.get("url")]
            mp4s.sort(key=lambda x: x.get("bit_rate") or x.get("bitrate") or 0, reverse=True)
            thumb = (info.get("preview_image") or {}).get("original_img_url", "")
            if mp4s:
                parsed = {
                    "kind": "video",
                    "url": mp4s[0]["url"],
                    "thumbnail_url": thumb,
                    "is_gif": typename == "ApiGif",
                    "media_id": mid,
                }
        if parsed:
            if mid:
                idx[mid] = parsed
            if mkey:
                idx[mkey] = parsed
    return idx


def render_video_tag(v: dict[str, Any]) -> str:
    """Render an Obsidian-compatible inline HTML5 video tag."""
    v_url = v.get("url", "")
    poster = v.get("thumbnail_url", "")
    poster_attr = f' poster="{poster}"' if poster else ""
    return (
        f'<video src="{v_url}"{poster_attr} controls playsinline '
        f'style="max-width: 100%; max-height: 480px; border-radius: 8px;"></video>'
    )


def apply_inline_markdown(
    text: str,
    inline_styles: list[dict[str, Any]] | None = None,
    entity_ranges: list[dict[str, Any]] | None = None,
    entity_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render DraftJS block text with `inlineStyleRanges` and `LINK` `entityRanges` (codepoint offsets)."""
    if not text:
        return ""
    n = len(text)
    styles: list[tuple[int, int, str]] = []
    for r in inline_styles or []:
        st = _normalize_style_name(r.get("style"))
        if not st:
            continue
        off = int(r.get("offset", 0))
        ln = int(r.get("length", 0))
        if ln > 0:
            styles.append((off, off + ln, st))

    links: list[tuple[int, int, str]] = []
    emap = entity_map or {}
    for er in entity_ranges or []:
        key = str(er.get("key", ""))
        ent = emap.get(key)
        if not ent or ent.get("type") != "LINK":
            continue
        url = (ent.get("data") or {}).get("url") or ""
        off = int(er.get("offset", 0))
        ln = int(er.get("length", 0))
        if url and ln > 0:
            s = max(0, min(n, off))
            e = max(0, min(n, off + ln))
            if s < e:
                links.append((s, e, url))

    if not links:
        return _render_styled_text(text, styles)

    # Sort and deduplicate non-overlapping links
    links.sort(key=lambda x: (x[0], -x[1]))
    filtered_links: list[tuple[int, int, str]] = []
    last_end = 0
    for s, e, url in links:
        if s >= last_end:
            filtered_links.append((s, e, url))
            last_end = e

    out: list[str] = []
    cursor = 0
    for ls, le, url in filtered_links:
        if cursor < ls:
            sub_styles = [
                (max(0, s - cursor), min(ls - cursor, e - cursor), st)
                for s, e, st in styles
                if s < ls and e > cursor
            ]
            out.append(_render_styled_text(text[cursor:ls], sub_styles))

        raw_anchor = text[ls:le]
        sub_styles = [
            (max(0, s - ls), min(le - ls, e - ls), st)
            for s, e, st in styles
            if s < le and e > ls
        ]
        styled_anchor = _render_styled_text(raw_anchor, sub_styles)
        # Preserve surrounding whitespace outside `[...](url)`
        m = re.match(r"^(\s*)(.*?)(\s*)$", styled_anchor, flags=re.S)
        lead, core, trail = m.groups() if m else ("", styled_anchor, "")
        if not core or raw_anchor.strip() == url.strip():
            out.append(styled_anchor)
        else:
            out.append(f"{lead}[{core}]({url}){trail}")
        cursor = le

    if cursor < n:
        sub_styles = [
            (max(0, s - cursor), min(n - cursor, e - cursor), st)
            for s, e, st in styles
            if s < n and e > cursor
        ]
        out.append(_render_styled_text(text[cursor:], sub_styles))

    return "".join(out)


def apply_note_tweet_richtext(raw_text: str, richtext: dict[str, Any] | None) -> str:
    """Apply `note_tweet.richtext.richtext_tags` (UTF-16 offsets) to raw Note Tweet text before unescaping."""
    if not raw_text:
        return ""
    tags = (richtext or {}).get("richtext_tags") or []
    if not tags:
        return raw_text
    u16_map = _utf16_to_py_map(raw_text)
    max_u16 = len(u16_map) - 1
    styles: list[tuple[int, int, str]] = []
    for tag in tags:
        f_u16 = max(0, min(max_u16, int(tag.get("from_index", 0))))
        t_u16 = max(0, min(max_u16, int(tag.get("to_index", 0))))
        ps, pe = u16_map[f_u16], u16_map[t_u16]
        if ps >= pe:
            continue
        for rtype in tag.get("richtext_types") or []:
            st = _normalize_style_name(rtype)
            if st:
                styles.append((ps, pe, st))
    return _render_styled_text(raw_text, styles)


def expand_and_unescape_tweet_text(
    raw_text: str,
    entities: dict[str, Any] | None,
    richtext: dict[str, Any] | None = None,
) -> str:
    """Render Note Tweet richtext (if any), unescape HTML entities, and expand t.co URLs."""
    if not raw_text:
        return ""
    text = apply_note_tweet_richtext(raw_text, richtext)
    # t.co URLs are ASCII without '&', so unescaping before replacing t.co is safe
    # and preserves '&' inside expanded_url query parameters.
    text = html_lib.unescape(text)
    if isinstance(entities, dict):
        for u in entities.get("urls", []) or []:
            short = u.get("url")
            expanded = u.get("expanded_url")
            if short and expanded:
                text = text.replace(short, expanded)
        for m in entities.get("media", []) or []:
            short = m.get("url")
            if short:
                text = text.replace(short, "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _format_caption(caption: str) -> str:
    caption = caption.strip()
    if not caption:
        return ""
    lines = [ln.strip() for ln in caption.splitlines() if ln.strip()]
    if len(lines) == 1:
        return f"*{lines[0]}*"
    return "\n".join(f"> {ln}" for ln in lines)


def render_article_content(
    content_state: dict[str, Any] | None,
    media_entities: list[dict[str, Any]] | None = None,
    *,
    media_resolver: Callable[[dict[str, Any]], str | None] | None = None,
    tweet_resolver: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """
    Render X-Article DraftJS `content_state` + `media_entities` into full Markdown.

    Returns:
        {
            "markdown": str,
            "has_video": bool,
            "media_items": list[dict],
            "tweet_ids": list[str],
        }
    """
    cs = content_state or {}
    blocks = cs.get("blocks") or []
    emap = normalize_entity_map(cs.get("entityMap"))
    media_idx = index_media_entities(media_entities)

    has_video = any(m.get("kind") == "video" for m in media_idx.values())
    referenced_media: list[dict[str, Any]] = []
    referenced_tweets: list[str] = []

    # Rendered segments as (group_kind, text), where consecutive list items share `\n`.
    segments: list[tuple[str, str]] = []
    ol_counters: dict[int, int] = {}
    code_buf: list[str] = []
    code_lang = ""

    def flush_code_buf() -> None:
        nonlocal code_buf, code_lang
        if not code_buf:
            return
        body = "\n".join(code_buf)
        fence = "````" if "```" in body else "```"
        segments.append(("block", f"{fence}{code_lang}\n{body}\n{fence}"))
        code_buf = []
        code_lang = ""

    for b in blocks:
        if not isinstance(b, dict):
            continue
        btype = b.get("type") or "unstyled"
        raw_txt = b.get("text") or ""
        depth = int(b.get("depth") or 0)

        if btype == "code-block":
            if not code_buf:
                code_lang = str((b.get("data") or {}).get("language") or "").strip()
            code_buf.append(raw_txt.rstrip("\n"))
            ol_counters.clear()
            continue

        flush_code_buf()

        if btype != "ordered-list-item":
            ol_counters.clear()

        if btype == "atomic":
            for er in b.get("entityRanges") or []:
                ekey = str(er.get("key", ""))
                ent = emap.get(ekey)
                if not ent:
                    continue
                etype = ent.get("type")
                edata = ent.get("data") or {}
                if etype == "MARKDOWN":
                    md_txt = (edata.get("markdown") or "").strip("\n")
                    if md_txt.strip():
                        segments.append(("block", md_txt))
                elif etype == "DIVIDER":
                    segments.append(("block", "---"))
                elif etype == "MEDIA":
                    caption = (edata.get("caption") or "").strip()
                    img_parts: list[str] = []
                    vid_parts: list[str] = []
                    for mi in edata.get("mediaItems") or []:
                        mid = str(mi.get("mediaId") or "")
                        minfo = media_idx.get(mid)
                        if not minfo:
                            continue
                        referenced_media.append(minfo)
                        if minfo["kind"] == "video":
                            has_video = True
                        resolved = media_resolver(minfo) if media_resolver else None
                        if resolved is None:
                            if minfo["kind"] == "image":
                                resolved = f"![image]({minfo['url']})"
                            else:
                                resolved = render_video_tag(minfo)
                        if resolved:
                            if minfo["kind"] == "image" and not resolved.lstrip().startswith("<video"):
                                img_parts.append(resolved)
                            else:
                                vid_parts.append(resolved)
                    block_chunks: list[str] = []
                    if img_parts:
                        block_chunks.append(" ".join(img_parts))
                    if vid_parts:
                        block_chunks.append("\n\n".join(vid_parts))
                    if block_chunks:
                        media_md = "\n\n".join(block_chunks)
                        if caption:
                            media_md = f"{media_md}\n{_format_caption(caption)}"
                        segments.append(("block", media_md))
                elif etype == "TWEET":
                    tid = str(edata.get("tweetId") or "")
                    if tid:
                        referenced_tweets.append(tid)
                        resolved_tw = tweet_resolver(tid) if tweet_resolver else None
                        if not resolved_tw:
                            resolved_tw = f"> [!quote] 嵌入推文\n> [查看原推](https://x.com/i/status/{tid})"
                        segments.append(("block", resolved_tw))
                elif etype == "LINK":
                    url = (edata.get("url") or "").strip()
                    if url:
                        segments.append(("block", url))
            continue

        # Text blocks
        if not raw_txt.strip():
            continue

        rendered = apply_inline_markdown(
            raw_txt,
            inline_styles=b.get("inlineStyleRanges"),
            entity_ranges=b.get("entityRanges"),
            entity_map=emap,
        ).strip()
        if not rendered:
            continue

        if btype == "header-one":
            segments.append(("block", f"## {rendered}"))
        elif btype == "header-two":
            segments.append(("block", f"### {rendered}"))
        elif btype == "header-three":
            segments.append(("block", f"#### {rendered}"))
        elif btype == "header-four":
            segments.append(("block", f"##### {rendered}"))
        elif btype == "blockquote":
            qlines = [f"> {ln}" if ln.strip() else ">" for ln in rendered.splitlines()]
            segments.append(("block", "\n".join(qlines)))
        elif btype == "unordered-list-item":
            indent = "  " * max(0, depth)
            segments.append(("ul", f"{indent}- {rendered}"))
        elif btype == "ordered-list-item":
            # Reset any deeper counters when returning to shallower depth
            for d in [k for k in ol_counters if k > depth]:
                del ol_counters[d]
            ol_counters[depth] = ol_counters.get(depth, 0) + 1
            indent = "   " * max(0, depth)
            segments.append(("ol", f"{indent}{ol_counters[depth]}. {rendered}"))
        else:
            segments.append(("block", rendered))

    flush_code_buf()

    if not segments:
        return {
            "markdown": "",
            "has_video": has_video,
            "media_items": referenced_media,
            "tweet_ids": referenced_tweets,
        }

    out_parts: list[str] = []
    prev_kind = ""
    for kind, text in segments:
        if not out_parts:
            out_parts.append(text)
        elif kind in ("ul", "ol") and kind == prev_kind:
            out_parts.append("\n" + text)
        else:
            out_parts.append("\n\n" + text)
        prev_kind = kind

    return {
        "markdown": "".join(out_parts),
        "has_video": has_video,
        "media_items": referenced_media,
        "tweet_ids": referenced_tweets,
    }
