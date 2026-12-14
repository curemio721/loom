#!/usr/bin/env python3
"""
Echo X (Twitter) 帖子 & X-Article -> Obsidian Markdown 转换脚本
特性：
- 文件名格式：YYYY-MM-DD - 标题.md（去掉作者名，按日期排序更清爽）
- 自动添加 cssclasses: [x-clipping]，配合 x-clipping-props.css 实现属性栏默认收起
- 连续多图自动合并到同一行，实现横向并排、放不下自动换行
- 纯 <video> 标签内嵌 X 视频直链（通过 api.fxtwitter.com，0 iCloud 占用，macOS & iOS 双端可播）
- 自动发现并独立归档关联的 Echo X-Article 到 Clippings/X/Articles/，并在原推文用封面图 + Obsidian 双链跳转
- 自动解析 Echo 的 [[x-tweet:{...}]] 引用推文为 Obsidian Callout
"""

import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

VAULT_ROOT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
OUT_NOTES_DIR = VAULT_ROOT / "Clippings" / "X"
OUT_ARTICLES_DIR = OUT_NOTES_DIR / "Articles"
OUT_ATTACH_DIR = VAULT_ROOT / "Attachments" / "x"
ECHO_WEB_ROOT = Path.home() / "Movies" / "Echo Clips" / "web"
ECHO_ARTICLES_DIR = ECHO_WEB_ROOT / "X - Article"

_ARTICLE_INDEX: dict[str, Path] | None = None
_CONVERTED_ARTICLES: dict[str, dict] = {}


def get_article_index() -> dict[str, Path]:
    """扫描 Echo 的 X - Article 目录，建立 noteID -> 目录路径 映射。"""
    global _ARTICLE_INDEX
    if _ARTICLE_INDEX is not None:
        return _ARTICLE_INDEX
    _ARTICLE_INDEX = {}
    if ECHO_ARTICLES_DIR.exists():
        for d in ECHO_ARTICLES_DIR.iterdir():
            if not d.is_dir():
                continue
            mp = d / "meta.json"
            if mp.exists():
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    nid = str(m.get("noteID") or "")
                    if nid:
                        _ARTICLE_INDEX[nid] = d
                except Exception:
                    pass
    return _ARTICLE_INDEX


def sanitize_filename(name: str, max_len: int = 50) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n]+', " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    if len(name) > max_len:
        name = name[:max_len].rstrip(" .,，。…")
    return name or "untitled"


def fetch_fxtwitter_videos(page_url: str) -> list[dict]:
    """通过公开 api.fxtwitter.com 获取视频 MP4 直链与缩略图（无需 Cookie）。"""
    m = re.search(r"(?:x\.com|twitter\.com)/([^/]+)/status/(\d+)", page_url or "")
    if not m:
        return []
    user, tweet_id = m.group(1), m.group(2)
    api_url = f"https://api.fxtwitter.com/{user}/status/{tweet_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Obsidian-Echo-Migrator/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tweet = data.get("tweet", {})
        vids = tweet.get("media", {}).get("videos", []) or []
        if not vids and tweet.get("quote"):
            vids = tweet["quote"].get("media", {}).get("videos", []) or []
        if not vids and isinstance(tweet.get("article"), dict):
            import x_markdown as xm  # local sibling module

            m_idx = xm.index_media_entities(tweet["article"].get("media_entities") or [])
            seen_urls: set[str] = set()
            for minfo in m_idx.values():
                if minfo.get("kind") == "video" and minfo.get("url") not in seen_urls:
                    seen_urls.add(minfo["url"])
                    vids.append({"url": minfo["url"], "thumbnail_url": minfo.get("thumbnail_url", "")})
        return vids
    except Exception as e:
        print(f"  [warn] fxtwitter fetch failed for {tweet_id}: {e}")
        return []


def yaml_quote(s: str) -> str:
    s = (s or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{s}"'


def render_video_tag(v: dict) -> str:
    v_url = v.get("url", "")
    poster = v.get("thumbnail_url", "")
    poster_attr = f' poster="{poster}"' if poster else ""
    return (
        f'<video src="{v_url}"{poster_attr} controls playsinline '
        f'style="max-width: 100%; max-height: 480px; border-radius: 8px;"></video>'
    )


def ensure_linked_article(note_id: str) -> dict | None:
    """如果 Echo 本地保存了对应的 X-Article，自动转换到 Clippings/X/Articles/ 并返回其链接与封面信息。"""
    if note_id in _CONVERTED_ARTICLES:
        return _CONVERTED_ARTICLES[note_id]
    idx = get_article_index()
    art_dir = idx.get(note_id)
    if not art_dir:
        return None
    out_path, cover_rel = convert_post(art_dir, is_article=True)
    info = {
        "stem": out_path.stem,
        "rel_path": f"Clippings/X/Articles/{out_path.stem}",
        "cover": cover_rel,
    }
    _CONVERTED_ARTICLES[note_id] = info
    return info


def parse_embedded_json_tags(
    text: str,
    copied_images: list[str] | None = None,
    fx_videos: list[dict] | None = None,
    used_img_indices: set[int] | None = None,
    used_vid_indices: set[int] | None = None,
) -> str:
    """将 Echo 的 [[x-tweet:{...}]] 和 [[x-article:{...}]] 转成 Obsidian Callout / 封面双链卡片，
    并把属于引用推文的 imageIndices / videoIndices 准确放进 Callout 内部。"""
    copied_images = copied_images or []
    fx_videos = fx_videos or []
    used_img_indices = used_img_indices if used_img_indices is not None else set()
    used_vid_indices = used_vid_indices if used_vid_indices is not None else set()

    def format_card(tag_type: str, raw_json: str) -> str:
        try:
            obj = json.loads(raw_json)
        except Exception:
            return ""
        if tag_type == "x-tweet":
            author = obj.get("author", "引用推文")
            q_text = (obj.get("text") or "").strip()
            q_url = obj.get("url", "")
            lines = [f"> [!quote] 引用推文 · {author}"]
            if q_text:
                for ln in q_text.splitlines():
                    lines.append(f"> {ln}" if ln.strip() else ">")

            # 把属于该引用推文的图片放到 Callout 内部（横向并排）
            q_img_indices = obj.get("imageIndices") or []
            q_imgs = []
            for idx in q_img_indices:
                if isinstance(idx, int) and 0 <= idx < len(copied_images):
                    q_imgs.append(f"![[{copied_images[idx]}]]")
                    used_img_indices.add(idx)
            if q_imgs:
                lines.append(">")
                lines.append("> " + " ".join(q_imgs))

            # 把属于该引用推文的视频放到 Callout 内部
            q_vid_indices = obj.get("videoIndices") or []
            q_vids = []
            for idx in q_vid_indices:
                if isinstance(idx, int) and 0 <= idx < len(fx_videos):
                    q_vids.append(render_video_tag(fx_videos[idx]))
                    used_vid_indices.add(idx)
            if q_vids:
                lines.append(">")
                for vt in q_vids:
                    lines.append(f"> {vt}")

            if q_url:
                lines.append(f"> [查看引用原推]({q_url})")
            return "\n".join(lines)
        elif tag_type == "x-article":
            art_id = str(obj.get("noteID") or "")
            title = obj.get("title", "X 长文")
            author = obj.get("author", "")
            preview = (obj.get("preview") or obj.get("summary") or obj.get("text") or "").strip()
            url = obj.get("url", "")

            linked = ensure_linked_article(art_id) if art_id else None
            if linked:
                wikilink = f"[[{linked['rel_path']}|{title}]]"
                lines = [f"> [!abstract] X 长文 · {wikilink}"]
                if linked.get("cover"):
                    lines.append(f"> ![[{linked['cover']}]]")
                if author:
                    lines.append(f"> **作者**：{author}")
                if preview:
                    lines.append(f"> {preview}")
                link_line = f"> 👉 [[{linked['rel_path']}|📖 打开本地完整长文]]"
                if url:
                    link_line += f" · [X 原文]({url})"
                lines.append(link_line)
                return "\n".join(lines)
            else:
                header = f"{title}（{author}）" if author else title
                lines = [f"> [!abstract] X 长文 · {header}"]
                if preview:
                    lines.append(f"> {preview}")
                if url:
                    lines.append(f"> [阅读原文]({url})")
                return "\n".join(lines)
        return ""

    out = []
    i = 0
    n = len(text)
    while i < n:
        m = re.match(r"\[\[(x-tweet|x-article):", text[i:])
        if m:
            tag_type = m.group(1)
            j = i + m.end()
            depth = 0
            in_str = False
            esc = False
            end_pos = -1
            k = j
            while k < n:
                ch = text[k]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0 and text[k + 1 : k + 3] == "]]":
                            end_pos = k + 3
                            break
                k += 1
            if end_pos != -1:
                raw_json = text[j : end_pos - 2]
                out.append(format_card(tag_type, raw_json))
                i = end_pos
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def convert_post(
    post_dir: Path,
    ai_meta: dict | None = None,
    is_article: bool = False,
) -> tuple[Path, str | None]:
    meta_path = post_dir / "meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    tweet_id = str(meta.get("noteID") or post_dir.name)
    if tweet_id.startswith("article_"):
        is_article = True

    author = meta.get("author", "")
    page_url = meta.get("pageURL", "")
    published = (meta.get("publishedAt") or meta.get("createdAt") or "")[:10]
    saved = (meta.get("createdAt") or "")[:10]
    has_video = bool(meta.get("hasVideo") or meta.get("savedVideoCount", 0) > 0)
    raw_text = (meta.get("text") or "").strip()

    ai_meta = ai_meta or {}
    # 标题保留完整不截断（仅文件名截断）
    raw_title = (meta.get("title") or "").strip()
    title = ai_meta.get("title") or (raw_title if raw_title else sanitize_filename(raw_text, 48))
    category = ai_meta.get("category", "长文归档" if is_article else "待分类")
    summary = ai_meta.get("summary", "")
    priority = ai_meta.get("priority", 7 if is_article else 5)

    # 1. 复制图片到 Obsidian Attachments/x/<tweet_id>/
    src_images_dir = post_dir / "images"
    copied_images: list[str] = []
    has_img_placeholder = bool(re.search(r"\[\[img:\d+\]\]", raw_text))
    if src_images_dir.exists() and (not has_video or has_img_placeholder or is_article):
        dst_img_dir = OUT_ATTACH_DIR / tweet_id
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        for img_file in sorted(src_images_dir.iterdir()):
            if img_file.is_file() and not img_file.name.startswith("."):
                shutil.copy2(img_file, dst_img_dir / img_file.name)
                copied_images.append(f"Attachments/x/{tweet_id}/{img_file.name}")

    cover_image = copied_images[0] if copied_images else None

    # 2. 获取在线视频直链（如有视频）
    fx_videos = fetch_fxtwitter_videos(page_url) if has_video else []

    # 3. 合并连续的 [[img:N]] 为同一行（实现横向并排 + 自动换行）
    body = re.sub(
        r"(\[\[img:\d+\]\])(?:\s*\n\s*(?=\[\[img:\d+\]\]))+",
        r"\1 ",
        raw_text,
    )

    used_img_indices: set[int] = set()
    used_vid_indices: set[int] = set()

    def repl_img(match: re.Match) -> str:
        idx = int(match.group(1))
        if 0 <= idx < len(copied_images):
            used_img_indices.add(idx)
            return f"![[{copied_images[idx]}]]"
        return ""

    def repl_vid(match: re.Match) -> str:
        idx = int(match.group(1))
        if 0 <= idx < len(fx_videos):
            used_vid_indices.add(idx)
            return render_video_tag(fx_videos[idx])
        return f"[查看原帖视频]({page_url})"

    body = re.sub(r"\[\[img:(\d+)\]\]", repl_img, body)
    body = re.sub(r"\[\[video:(\d+)\]\]", repl_vid, body)
    body = parse_embedded_json_tags(
        body,
        copied_images=copied_images,
        fx_videos=fx_videos,
        used_img_indices=used_img_indices,
        used_vid_indices=used_vid_indices,
    )

    # X-Article 特殊排版优化：
    # 1) 把正文开头位于 https://x.com/i/article/... 之前（含该链接行）的外层导语收进默认折叠 Callout
    # 2) 去掉正文里与顶部 H1 重复的 ## 标题行，避免大纲出现重复主/子标题
    if is_article:
        art_link_m = re.search(r"^(.*?https?://(?:x|twitter)\.com/i/article/\d+[^\n]*)\n+", body, flags=re.S)
        if art_link_m:
            lead_text = art_link_m.group(1).strip()
            rest = body[art_link_m.end() :].lstrip()
            lead_lines = [f"> {ln}" if ln.strip() else ">" for ln in lead_text.splitlines()]
            folded_lead = "> [!quote]- 原推导语（点击展开）\n" + "\n".join(lead_lines)
            body = folded_lead + "\n\n" + rest

        # 移除与顶部 H1 重复的 ## 标题行（忽略前后空白与常见标点差异）
        norm_h1 = re.sub(r"\s+", "", title).lower()
        new_lines = []
        removed_dup = False
        for ln in body.splitlines():
            if not removed_dup:
                hm = re.match(r"^#{1,3}\s+(.+)$", ln.strip())
                if hm:
                    norm_h = re.sub(r"\s+", "", hm.group(1)).lower()
                    if norm_h == norm_h1 or (len(norm_h1) >= 12 and (norm_h.startswith(norm_h1[:12]) or norm_h1.startswith(norm_h[:12]))):
                        removed_dup = True
                        continue
            new_lines.append(ln)
        body = "\n".join(new_lines)
        body = re.sub(r"\n{3,}", "\n\n", body).strip()

    remaining_imgs = [p for i, p in enumerate(copied_images) if i not in used_img_indices]
    if remaining_imgs:
        body += "\n\n" + " ".join(f"![[{p}]]" for p in remaining_imgs)

    remaining_vids = [v for i, v in enumerate(fx_videos) if i not in used_vid_indices]
    if has_video and remaining_vids:
        body += "\n\n" + "\n\n".join(render_video_tag(v) for v in remaining_vids)

    # 4. 读取 Echo 已有的图片 OCR（如有）
    ocr_section = ""
    ocr_file = post_dir / ".echo-image-ocr.json"
    if ocr_file.exists():
        try:
            with open(ocr_file, "r", encoding="utf-8") as f:
                ocr_data = json.load(f)
            ocr_texts = []
            if isinstance(ocr_data, dict):
                for k, v in ocr_data.items():
                    txt = v.get("text", "") if isinstance(v, dict) else str(v)
                    if txt.strip():
                        ocr_texts.append(f"**{k}**\n{txt.strip()}")
            if ocr_texts:
                joined = "\n\n".join(ocr_texts).replace("\n", "\n> ")
                ocr_section = f"\n\n> [!note]- 图片 OCR 文本\n> {joined}\n"
        except Exception:
            pass

    # 5. 生成 Markdown（含 cssclasses: [x-clipping] 默认收起属性）
    tag_name = "clippings/x-article" if is_article else "clippings/x"
    frontmatter = "\n".join(
        [
            "---",
            f"title: {yaml_quote(title)}",
            f"source: {'x-article' if is_article else 'x'}",
            f"author: {yaml_quote(author)}",
            f"tweet_id: {yaml_quote(tweet_id)}",
            f"url: {yaml_quote(page_url)}",
            f"published: {published}",
            f"saved: {saved}",
            f"category: {yaml_quote(category)}",
            f"summary: {yaml_quote(summary)}",
            f"priority: {priority}",
            "status: unread",
            f"has_video: {'true' if has_video else 'false'}",
            "cssclasses:",
            "  - x-clipping",
            "tags:",
            f"  - {tag_name}",
            "---",
        ]
    )

    if summary:
        header = (
            f"# {title}\n\n"
            f"> **作者**：{author} · **发布**：{published} · [查看原帖]({page_url})<br>"
            f"**AI 摘要**：{summary}\n"
        )
    else:
        header = f"# {title}\n\n> **作者**：{author} · **发布**：{published} · [查看原帖]({page_url})\n"

    md_content = f"{frontmatter}\n\n{header}\n{body}{ocr_section}\n"

    out_dir = OUT_ARTICLES_DIR if is_article else OUT_NOTES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    # 文件名去掉作者名：日期 - 标题.md（若同日同标题撞车且 tweet_id 不同，追加短 ID 防覆盖）
    base_stem = f"{published or saved} - {sanitize_filename(title, 48)}"
    out_path = out_dir / f"{base_stem}.md"
    if out_path.exists():
        try:
            existing_txt = out_path.read_text(encoding="utf-8")
            if f'tweet_id: "{tweet_id}"' not in existing_txt:
                out_path = out_dir / f"{base_stem} ({tweet_id[-5:]}).md"
        except Exception:
            out_path = out_dir / f"{base_stem} ({tweet_id[-5:]}).md"
    out_path.write_text(md_content, encoding="utf-8")
    return out_path, cover_image


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 echo_x_to_obsidian.py <post_dir> [...]")
        sys.exit(1)
    for arg in sys.argv[1:]:
        p = Path(arg).expanduser()
        out, _ = convert_post(p)
        print("Converted:", out)
