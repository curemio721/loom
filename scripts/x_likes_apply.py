#!/usr/bin/env python3
"""
将 pending_tweets.json + AI 打标元数据写入 Obsidian Clippings/X/，并永久记录到 synced_ids.json。
用法:
  python3 x_likes_apply.py [--ai-meta ~/.config/x-to-obsidian/pending_ai_meta.json]
"""

import argparse
import html as html_lib
import json
import re
import sys
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import x_markdown as xm  # noqa: E402

CFG_DIR = Path.home() / ".config" / "x-to-obsidian"
PENDING_PATH = CFG_DIR / "pending_tweets.json"
DEFAULT_AI_META_PATH = CFG_DIR / "pending_ai_meta.json"
SYNCED_PATH = CFG_DIR / "synced_ids.json"

VAULT_ROOT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
OUT_NOTES_DIR = VAULT_ROOT / "Clippings" / "X"
OUT_ARTICLES_DIR = OUT_NOTES_DIR
OUT_ATTACH_DIR = VAULT_ROOT / "Attachments" / "x"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


def is_cjk_dominant(text: str) -> bool:
    sample = re.sub(r"\s+", "", text or "")[:60]
    if not sample:
        return False
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", sample))
    return cjk_count >= 2 and (cjk_count / len(sample) >= 0.15 or cjk_count >= 6)


def _is_intra_token_punct(s: str, idx: int) -> bool:
    """判断 ASCII '.'、':'、',' 是否位于字母/数字之间（如 Qwen3.5、Claude 3.7、10:30、1,000）。"""
    if idx <= 0 or idx + 1 >= len(s):
        return False
    return (
        s[idx] in ".:,"
        and s[idx - 1].isascii()
        and s[idx - 1].isalnum()
        and s[idx + 1].isascii()
        and s[idx + 1].isalnum()
    )


def strip_leading_tweet_noise(text: str) -> str:
    """剥离正文开头的 RT 前缀、@mention 与 https://... 裸链接，并清理残留裸链接。"""
    s = html_lib.unescape(text or "").replace("\r\n", "\n").replace("\r", "\n")
    leading_patterns = (
        re.compile(r"^\s*RT\b(?:\s*@[A-Za-z0-9_]+)*\s*[:：]?\s*", re.IGNORECASE),
        re.compile(r"^\s*@[A-Za-z0-9_]+\s*[:：,]?\s*"),
        re.compile(r"^\s*https?://\S+\s*", re.IGNORECASE),
    )
    changed = True
    while changed and s:
        changed = False
        for pat in leading_patterns:
            ns = pat.sub("", s, count=1)
            if ns != s:
                s = ns
                changed = True
                break

    cleaned_lines: list[str] = []
    for ln in s.splitlines():
        ln = re.sub(r"https?://\S+", " ", ln, flags=re.IGNORECASE)
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        if ln:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def soft_truncate_title(text: str) -> str:
    """按中/英文区分进行确定性软截断：中文 25~30 字（优先换行/句号/逗号），英文 50~60 字符（完整单词边界）。"""
    cleaned = strip_leading_tweet_noise(text)
    if not cleaned:
        return ""
    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return ""

    joined = " ".join(lines)
    if is_cjk_dominant(joined):
        if len(lines) > 1 and 8 <= len(lines[0]) <= 30:
            candidate = lines[0]
        else:
            candidate = lines[0] if len(lines[0]) > 30 else joined
            if len(candidate) > 30:
                window = candidate[:30]
                cut = -1
                for i in range(len(window) - 1, 13, -1):
                    if window[i] in "。！？；.!?;":
                        if _is_intra_token_punct(candidate, i):
                            continue
                        cut = i
                        break
                if cut == -1:
                    for i in range(len(window) - 1, 14, -1):
                        if window[i] in "，,、：:":
                            if _is_intra_token_punct(candidate, i):
                                continue
                            cut = i
                            break
                if cut != -1:
                    candidate = window[:cut]
                else:
                    target = 28
                    if (
                        len(candidate) > target
                        and (
                            (
                                candidate[target - 1].isascii()
                                and (candidate[target - 1].isalnum() or candidate[target - 1] in ".:")
                            )
                            and (
                                candidate[target].isascii()
                                and (candidate[target].isalnum() or candidate[target] in ".:")
                            )
                        )
                    ):
                        sp = candidate[:target].rfind(" ")
                        candidate = candidate[:sp] if sp >= 18 else candidate[:target]
                    else:
                        candidate = candidate[:target]
        return candidate.rstrip(" .,，。、：:;；!！?？…—-")

    # English / Latin content: 50~60 chars on complete word boundary
    if len(lines) > 1 and 15 <= len(lines[0]) <= 60:
        candidate = lines[0]
    else:
        candidate = lines[0] if len(lines[0]) > 60 else joined
        if len(candidate) > 60:
            if re.match(r"[\s.,;:!?()\[\]\"'—–-]", candidate[60]) and not _is_intra_token_punct(candidate, 60):
                candidate = candidate[:60]
            else:
                sp = candidate[:60].rfind(" ")
                candidate = candidate[:sp] if sp >= 25 else candidate[:60]
    return candidate.rstrip(" .,;:!?—–-")


def derive_tweet_title(tweet: dict) -> str:
    """X-Article 保留原作者标题（含 HTML 实体解码）；无标题推文使用确定性软截断标题。"""
    art = tweet.get("article")
    if isinstance(art, dict) and (art.get("title") or "").strip():
        return html_lib.unescape(str(art["title"])).strip()
    title = soft_truncate_title(tweet.get("text") or "")
    if title:
        return title
    q = tweet.get("quote")
    if isinstance(q, dict) and q.get("text"):
        q_title = soft_truncate_title(q["text"])
        if q_title:
            return q_title
    tid = str(tweet.get("tweet_id") or "")
    return f"X 推文 {tid[-6:]}" if tid else "X 推文"


def sanitize_filename(name: str, max_len: int = 64) -> str:
    # Strip Unicode unassigned/private-use/surrogate/control/format chars rejected by macOS APFS (Errno 92 EILSEQ)
    cleaned = "".join(ch for ch in (name or "") if unicodedata.category(ch) not in ("Cn", "Co", "Cs", "Cc", "Cf"))
    name = re.sub(r'[\\/:*?"<>|\r\n#^\[\]]+', " ", cleaned)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if len(name) > max_len:
        if (
            not is_cjk_dominant(name)
            and len(name) > max_len
            and (not re.match(r"[\s.,;:!?-]", name[max_len]) or _is_intra_token_punct(name, max_len))
        ):
            sp = name[:max_len].rfind(" ")
            name = name[:sp] if sp >= max_len // 2 else name[:max_len]
        else:
            name = name[:max_len]
        name = name.rstrip(" .,，。…-")
    return name or "untitled"


def yaml_quote(s: str) -> str:
    s = (s or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{s}"'


render_video_tag = xm.render_video_tag
_FX_TWEET_CACHE: dict[str, dict | None] = {}
_LOCAL_ARTICLE_CACHE: dict[Path, dict[str, dict]] = {}


def _callout_lines(text: str) -> list[str]:
    return [f"> {ln}" if ln.strip() else ">" for ln in text.splitlines()]


def get_local_article_index(notes_dir: Path) -> dict[str, dict]:
    """Scan `notes_dir` for existing `source: x-article` notes keyed by `tweet_id`."""
    resolved = notes_dir.resolve()
    if resolved in _LOCAL_ARTICLE_CACHE:
        return _LOCAL_ARTICLE_CACHE[resolved]
    idx: dict[str, dict] = {}
    if notes_dir.exists():
        for p in notes_dir.glob("*.md"):
            try:
                head = p.read_text(encoding="utf-8", errors="ignore")[:1000]
            except Exception:
                continue
            if "source: x-article" not in head:
                continue
            tm = re.search(r'^tweet_id:\s*"?([^"\n]+)"?$', head, re.M)
            if not tm:
                continue
            title_m = re.search(r'^title:\s*"(.+?)"\s*$', head, re.M)
            cover_m = re.search(r'^cover:\s*"?\[\[([^\]]+)\]\]"?\s*$', head, re.M)
            idx[tm.group(1).strip()] = {
                "rel_path": f"Clippings/X/{p.stem}",
                "title": title_m.group(1) if title_m else p.stem,
                "cover": cover_m.group(1) if cover_m else None,
            }
    _LOCAL_ARTICLE_CACHE[resolved] = idx
    return idx


def download_image(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    try:
        # 请求高清原图
        dl_url = url
        if "pbs.twimg.com/media/" in url and "name=" not in url:
            sep = "&" if "?" in url else "?"
            dl_url = f"{url}{sep}name=large"
        req = urllib.request.Request(dl_url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=15) as resp:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(resp.read())
        return True
    except Exception as e:
        print(f"  [warn] image download failed {url}: {e}")
        return False


def download_all_images(tid: str, urls: list[str], prefix: str = "", start_idx: int = 1) -> list[str]:
    if not urls:
        return []
    dst_dir = OUT_ATTACH_DIR / tid
    results: list[tuple[int, str]] = []
    tasks = []
    for idx, u in enumerate(urls, start_idx):
        ext = ".jpg"
        m = re.search(r"\.(png|jpg|jpeg|webp|gif)(?:\?|$)", u, flags=re.I)
        if m:
            ext = "." + m.group(1).lower()
        fname = f"{prefix}{idx:02d}{ext}"
        tasks.append((idx, u, dst_dir / fname, f"Attachments/x/{tid}/{fname}"))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [(idx, rel, ex.submit(download_image, u, dst)) for idx, u, dst, rel in tasks]
        for idx, rel, fut in futs:
            if fut.result():
                results.append((idx, rel))

    results.sort(key=lambda x: x[0])
    return [rel for _, rel in results]


def unique_out_path(out_dir: Path, base_stem: str, tid: str) -> Path:
    candidates = [
        out_dir / f"{base_stem}.md",
        out_dir / f"{base_stem} ({tid[-5:]}).md",
        out_dir / f"{base_stem} ({tid}).md",
    ]
    for path in candidates:
        if not path.exists():
            return path
        try:
            existing = path.read_text(encoding="utf-8")
            if f'tweet_id: "{tid}"' in existing:
                return path
        except Exception:
            pass
    idx = 2
    while True:
        path = out_dir / f"{base_stem} ({tid}-{idx}).md"
        if not path.exists():
            return path
        idx += 1


def fetch_fxtwitter_tweet(tweet_id_or_url: str) -> dict | None:
    """通过公开 api.fxtwitter.com 拉取推文（含 X-Article content_state 与 media_entities），带内存缓存。"""
    m = re.search(r"(?:x\.com|twitter\.com)/([^/]+)/status/(\d+)", tweet_id_or_url or "")
    if m:
        user, tid = m.group(1), m.group(2)
    elif re.fullmatch(r"\d+", (tweet_id_or_url or "").strip()):
        user, tid = "i", tweet_id_or_url.strip()
    else:
        return None
    if tid in _FX_TWEET_CACHE:
        return _FX_TWEET_CACHE[tid]
    api_url = f"https://api.fxtwitter.com/{user}/status/{tid}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tw = data.get("tweet")
        if not isinstance(tw, dict):
            _FX_TWEET_CACHE[tid] = None
            return None
        _FX_TWEET_CACHE[tid] = tw
        return tw
    except Exception:
        _FX_TWEET_CACHE[tid] = None
        return None


def fetch_fxtwitter_article(page_url: str) -> dict | None:
    """当 Likes 列表未返回完整 X-Article 时，通过公开 api.fxtwitter.com 补拉 content_state 与 media_entities。"""
    tw = fetch_fxtwitter_tweet(page_url)
    if not tw:
        return None
    art = tw.get("article")
    if not isinstance(art, dict):
        return None
    content = art.get("content") or {}
    media_entities = art.get("media_entities") or []
    rendered = xm.render_article_content(content, media_entities)
    cover = (art.get("cover_media") or {}).get("media_info", {}).get("original_img_url", "")
    return {
        "article_id": f"article_{art['id']}" if art.get("id") else "",
        "title": html_lib.unescape(art.get("title", "") or ""),
        "preview": html_lib.unescape(art.get("preview_text", "") or ""),
        "cover_url": cover,
        "content_state": content,
        "media_entities": media_entities,
        "has_video": rendered["has_video"],
        "full_text": rendered["markdown"],
    }


def render_embedded_tweet_callout(tweet_id: str, parent_attach_id: str, notes_dir: Path) -> str:
    """将 X-Article 中嵌入的 TWEET 实体渲染为 Obsidian Callout（支持内嵌推文与关联长文）。"""
    tw = fetch_fxtwitter_tweet(tweet_id)
    fallback_url = f"https://x.com/i/status/{tweet_id}"
    if not tw:
        return f"> [!quote] 嵌入推文\n> [查看原推]({fallback_url})"

    author_obj = tw.get("author") or {}
    name = author_obj.get("name") or ""
    sname = author_obj.get("screen_name") or ""
    author = f"{name} (@{sname})" if sname else (name or "嵌入推文")
    tw_url = tw.get("url") or fallback_url

    art = tw.get("article")
    if isinstance(art, dict) and art.get("title"):
        art_id = f"article_{art['id']}" if art.get("id") else ""
        art_title = html_lib.unescape(art.get("title") or "X 长文")
        preview = html_lib.unescape((art.get("preview_text") or "").strip())
        local = get_local_article_index(notes_dir).get(art_id) if art_id else None
        if local:
            lines = [f"> [!abstract] X 长文 · [[{local['rel_path']}|{art_title}]]"]
            if local.get("cover"):
                lines.append(f"> ![[{local['cover']}]]")
            if preview:
                lines.extend(_callout_lines(preview))
            lines.append(f"> 👉 [[{local['rel_path']}|📖 打开本地完整长文]] · [X 原文]({tw_url})")
        else:
            lines = [f"> [!abstract] X 长文 · {art_title}（{author}）"]
            if preview:
                lines.extend(_callout_lines(preview))
            lines.append(f"> [阅读原文]({tw_url})")
        return "\n".join(lines)

    raw_text = html_lib.unescape((tw.get("text") or "").strip())
    lines = [f"> [!quote] 引用推文 · {author}"]
    if raw_text:
        lines.extend(_callout_lines(raw_text))
    media = tw.get("media") or {}
    photos = [p.get("url") for p in (media.get("photos") or []) if p.get("url")]
    if photos:
        rel_imgs = download_all_images(parent_attach_id, photos, prefix=f"tw_{tweet_id}_")
        if rel_imgs:
            lines.append(">")
            lines.append("> " + " ".join(f"![[{p}]]" for p in rel_imgs))
    videos = media.get("videos") or []
    if videos:
        lines.append(">")
        for v in videos:
            lines.append(f"> {render_video_tag(v)}")
    lines.append(f"> [查看原推]({tw_url})")
    return "\n".join(lines)


def _download_article_inline_images(
    art_id: str,
    media_entities: list[dict],
    start_idx: int,
) -> dict[str, str]:
    """Download all ApiImage entries in `media_entities` and return {original_url: local_wikilink_path}."""
    idx_map = xm.index_media_entities(media_entities)
    unique_urls: list[str] = []
    seen_urls: set[str] = set()
    for info in idx_map.values():
        if info.get("kind") == "image":
            u = info.get("url", "")
            if u and u not in seen_urls:
                seen_urls.add(u)
                unique_urls.append(u)
    if not unique_urls:
        return {}
    dst_dir = OUT_ATTACH_DIR / art_id
    url_to_rel: dict[str, str] = {}
    tasks: list[tuple[str, Path, str]] = []
    for i, u in enumerate(unique_urls, start_idx):
        ext = ".jpg"
        m = re.search(r"\.(png|jpg|jpeg|webp|gif)(?:\?|$)", u, flags=re.I)
        if m:
            ext = "." + m.group(1).lower()
        fname = f"{i:02d}{ext}"
        tasks.append((u, dst_dir / fname, f"Attachments/x/{art_id}/{fname}"))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [(u, rel, ex.submit(download_image, u, dst)) for u, dst, rel in tasks]
        for u, rel, fut in futs:
            if fut.result():
                url_to_rel[u] = rel
    return url_to_rel


def _render_article_body(art: dict, art_id: str, notes_dir: Path) -> tuple[str, bool]:
    """Render full X-Article body (downloading inline images and resolving embedded tweets)."""
    cs = art.get("content_state") or {}
    me = art.get("media_entities") or []
    if cs.get("blocks"):
        start_idx = 2 if art.get("cover_url") else 1
        img_map = _download_article_inline_images(art_id, me, start_idx=start_idx)

        def media_resolver(minfo: dict) -> str | None:
            if minfo.get("kind") == "image":
                rel = img_map.get(minfo.get("url", ""))
                if rel:
                    return f"![[{rel}]]"
                return f"![image]({minfo['url']})"
            return render_video_tag(minfo)

        def tweet_resolver(tid: str) -> str | None:
            return render_embedded_tweet_callout(tid, art_id, notes_dir)

        rendered = xm.render_article_content(
            cs,
            me,
            media_resolver=media_resolver,
            tweet_resolver=tweet_resolver,
        )
        return rendered["markdown"], bool(rendered["has_video"])
    return (art.get("full_text") or "").strip(), bool(art.get("has_video"))


def write_article(tweet: dict, ai: dict) -> dict | None:
    art = tweet.get("article")
    if not art:
        return None
    has_cs = bool((art.get("content_state") or {}).get("blocks"))
    needs_fx = (not art.get("full_text")) or ("content_state" in art and not has_cs)
    if needs_fx:
        fx = fetch_fxtwitter_article(tweet.get("url", ""))
        if fx and (fx.get("full_text") or (fx.get("content_state") or {}).get("blocks")):
            art = dict(art)
            for k in ("full_text", "content_state", "media_entities", "has_video", "preview"):
                if fx.get(k) is not None and (not art.get(k) or k in ("content_state", "media_entities", "has_video")):
                    art[k] = fx[k]
            if not art.get("cover_url") and fx.get("cover_url"):
                art["cover_url"] = fx["cover_url"]
            if not art.get("title") and fx.get("title"):
                art["title"] = fx["title"]
    if not art.get("full_text") and not (art.get("content_state") or {}).get("blocks"):
        return None

    art_id = art["article_id"]
    title = html_lib.unescape((art.get("title") or "").strip()) or derive_tweet_title(tweet) or "X Article"
    published = tweet["published"]
    saved = tweet["saved"]
    author = tweet["author"]
    page_url = tweet["url"]
    category = ai.get("category") or "长文归档"

    cover_rel = None
    if art.get("cover_url"):
        imgs = download_all_images(art_id, [art["cover_url"]], start_idx=1)
        if imgs:
            cover_rel = imgs[0]

    body_md, has_video = _render_article_body(art, art_id, OUT_NOTES_DIR)
    if not body_md:
        return None

    cover_line = f'cover: "[[{cover_rel}]]"' if cover_rel else ""
    fm_lines = [
        "---",
        f"title: {yaml_quote(title)}",
        "source: x-article",
        f"author: {yaml_quote(author)}",
        f"tweet_id: {yaml_quote(art_id)}",
        f"url: {yaml_quote(page_url)}",
        f"published: {published}",
        f"saved: {saved}",
        f"category: {yaml_quote(category)}",
        "read: false",
        f"has_video: {'true' if has_video else 'false'}",
    ]
    if cover_line:
        fm_lines.append(cover_line)
    fm_lines.extend(["cssclasses:", "  - x-clipping", "tags:", "  - clippings/x-article", "---"])
    frontmatter = "\n".join(fm_lines)

    header = f"# {title}\n\n> **作者**：{author} · **发布**：{published} · [查看原帖]({page_url})\n"

    parts = []
    if tweet.get("text"):
        lead = "\n".join(_callout_lines(tweet["text"]))
        parts.append(f"> [!quote]- 原推导语（点击展开）\n{lead}")
    if cover_rel:
        parts.append(f"![[{cover_rel}]]")
    parts.append(body_md)

    OUT_ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    base_stem = f"{published or saved} - {sanitize_filename(title, 64)}"
    out_path = unique_out_path(OUT_ARTICLES_DIR, base_stem, art_id)
    out_path.write_text(f"{frontmatter}\n\n{header}\n" + "\n\n".join(parts) + "\n", encoding="utf-8")

    info = {
        "article_id": art_id,
        "rel_path": f"Clippings/X/{out_path.stem}",
        "cover": cover_rel,
        "title": title,
    }
    get_local_article_index(OUT_NOTES_DIR)[art_id] = {
        "rel_path": info["rel_path"],
        "title": title,
        "cover": cover_rel,
    }
    return info


def write_tweet(tweet: dict, ai: dict) -> tuple[Path, list[str]]:
    tid = tweet["tweet_id"]
    author = tweet["author"]
    page_url = tweet["url"]
    published = tweet["published"]
    saved = tweet["saved"]

    # 如果本身包含完整 X-Article，先独立归档长文
    linked_art = write_article(tweet, ai)
    synced_new_ids = [tid]
    if linked_art:
        synced_new_ids.append(linked_art["article_id"])

    title = linked_art["title"] if linked_art else derive_tweet_title(tweet)
    category = ai.get("category") or "待分类"

    has_video = bool(tweet.get("videos") or (tweet.get("quote") and tweet["quote"].get("videos")))

    # 下载主推文图片
    main_imgs = download_all_images(tid, tweet.get("images") or [])

    body_parts = []
    translation = (ai.get("translation") or "").strip()
    orig_text = (tweet.get("text") or "").strip()
    if translation:
        body_parts.append(translation)
    elif orig_text:
        body_parts.append(orig_text)
    if main_imgs:
        body_parts.append(" ".join(f"![[{p}]]" for p in main_imgs))
    if tweet.get("videos"):
        body_parts.append("\n\n".join(render_video_tag(v) for v in tweet["videos"]))

    # 如果有 X-Article，生成封面图 + 双链跳转卡片
    if linked_art:
        card = [f"> [!abstract] X 长文 · [[{linked_art['rel_path']}|{linked_art['title']}]]"]
        if linked_art.get("cover"):
            card.append(f"> ![[{linked_art['cover']}]]")
        if tweet["article"].get("preview"):
            card.extend(_callout_lines(tweet["article"]["preview"].strip()))
        card.append(f"> 👉 [[{linked_art['rel_path']}|📖 打开本地完整长文]] · [X 原文]({page_url})")
        body_parts.append("\n".join(card))
    elif tweet.get("article"):
        art = tweet["article"]
        card = [f"> [!abstract] X 长文 · {art.get('title', 'X Article')}"]
        if art.get("preview"):
            card.extend(_callout_lines(art["preview"].strip()))
        card.append(f"> [阅读原文]({page_url})")
        body_parts.append("\n".join(card))

    # 如果有引用推文，把引用推文及其图片/视频/关联 X-Article 完整放进 Callout 内部
    q = tweet.get("quote")
    if q:
        q_imgs = download_all_images(tid, q.get("images") or [], prefix="q_")
        qlines = [f"> [!quote] 引用推文 · {q.get('author', '引用推文')}"]
        q_art = q.get("article")
        q_text = (q.get("text") or "").strip()
        if q_text and not (q_art and re.fullmatch(r"https?://(?:x|twitter)\.com/i/article/\d+", q_text)):
            qlines.extend(_callout_lines(q_text))
        if q_art:
            q_art_id = q_art.get("article_id", "")
            q_art_title = html_lib.unescape(q_art.get("title") or "X 长文")
            local_q_art = get_local_article_index(OUT_NOTES_DIR).get(q_art_id) if q_art_id else None
            if local_q_art:
                qlines.append(f"> **长文**：[[{local_q_art['rel_path']}|{q_art_title}]]")
            else:
                qlines.append(f"> **长文**：{q_art_title}")
            q_preview = html_lib.unescape((q_art.get("preview") or "").strip())
            if q_preview:
                qlines.extend(_callout_lines(q_preview))
        if q_imgs:
            qlines.append(">")
            qlines.append("> " + " ".join(f"![[{p}]]" for p in q_imgs))
        if q.get("videos"):
            qlines.append(">")
            for v in q["videos"]:
                qlines.append(f"> {render_video_tag(v)}")
        if q.get("url"):
            qlines.append(f"> [查看引用原推]({q['url']})")
        body_parts.append("\n".join(qlines))

    # 若有非中文译文，在末尾附加 Obsidian 原生折叠 Callout（Live Preview & Reading View 均完美折叠，且转义标题避免污染大纲）
    if translation and orig_text and translation != orig_text:
        lang_code = (tweet.get("lang") or "原文").strip().lower()
        lang_names = {
            "en": "英文",
            "ja": "日语",
            "es": "西班牙语",
            "fr": "法语",
            "de": "德语",
            "pt": "葡萄牙语",
            "ko": "韩语",
            "ru": "俄语",
            "it": "意大利语",
            "nl": "荷兰语",
            "ar": "阿拉伯语",
            "tr": "土耳其语",
            "vi": "越南语",
            "pl": "波兰语",
            "hi": "印地语",
            "id": "印尼语",
            "th": "泰语",
            "uk": "乌克兰语",
            "sv": "瑞典语",
            "he": "希伯来语",
            "tl": "他加禄语",
        }
        lang_label = lang_names.get(lang_code, lang_code)
        orig_lines = []
        in_fence = False
        for ln in orig_text.splitlines():
            stripped = ln.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
            s = re.sub(r"^>\s*\[![^\]]+\]-?\s*", "【引用】", ln.rstrip())
            if not in_fence:
                s = re.sub(r"^(#{1,6})\s+", r"\\\1 ", s)
            orig_lines.append(f"> {s}" if s.strip() else ">")
        body_parts.append(f"> [!note]- 查看原文（{lang_label}）\n" + "\n".join(orig_lines))

    # 提取封面图用于 Bases Cards 视图（优先本地图片，其次长文封面，其次视频缩略图）
    cover_val = ""
    if main_imgs:
        cover_val = f'"[[{main_imgs[0]}]]"'
    elif linked_art and linked_art.get("cover"):
        cover_val = f'"[[{linked_art["cover"]}]]"'
    elif tweet.get("videos") and tweet["videos"][0].get("thumbnail_url"):
        cover_val = f'"{tweet["videos"][0]["thumbnail_url"]}"'
    elif q and q.get("videos") and q["videos"][0].get("thumbnail_url"):
        cover_val = f'"{q["videos"][0]["thumbnail_url"]}"'

    fm_lines = [
        "---",
        f"title: {yaml_quote(title)}",
        "source: x",
        f"author: {yaml_quote(author)}",
        f"tweet_id: {yaml_quote(tid)}",
        f"url: {yaml_quote(page_url)}",
        f"published: {published}",
        f"saved: {saved}",
        f"category: {yaml_quote(category)}",
        "read: false",
        f"has_video: {'true' if has_video else 'false'}",
    ]
    if cover_val:
        fm_lines.append(f"cover: {cover_val}")
    fm_lines.extend(["cssclasses:", "  - x-clipping", "tags:", "  - clippings/x", "---"])
    frontmatter = "\n".join(fm_lines)

    header = f"# {title}\n\n> **作者**：{author} · **发布**：{published} · [查看原帖]({page_url})\n"

    OUT_NOTES_DIR.mkdir(parents=True, exist_ok=True)
    base_stem = f"{published or saved} - {sanitize_filename(title, 64)}"
    out_path = unique_out_path(OUT_NOTES_DIR, base_stem, tid)
    out_path.write_text(f"{frontmatter}\n\n{header}\n" + "\n\n".join(body_parts) + "\n", encoding="utf-8")
    return out_path, synced_new_ids


def main():
    parser = argparse.ArgumentParser(description="将待处理 X Likes 写入 Obsidian 并更新永久去重库")
    parser.add_argument("--ai-meta", type=str, default=str(DEFAULT_AI_META_PATH), help="AI 打标 JSON 路径")
    args = parser.parse_args()

    if not PENDING_PATH.exists():
        print(f"[INFO] 没有待处理文件: {PENDING_PATH}")
        return
    pending = json.loads(PENDING_PATH.read_text(encoding="utf-8"))
    if not pending:
        print("[INFO] 本次没有新增推文需要写入。")
        return

    ai_path = Path(args.ai_meta).expanduser()
    ai_map = json.loads(ai_path.read_text(encoding="utf-8")) if ai_path.exists() else {}
    synced = json.loads(SYNCED_PATH.read_text(encoding="utf-8")) if SYNCED_PATH.exists() else {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    written = 0
    for tw in pending:
        tid = tw["tweet_id"]
        ai = ai_map.get(tid, {})
        out_path, new_ids = write_tweet(tw, ai)
        for nid in new_ids:
            synced[nid] = {"synced_at": now, "source": "x_likes_sync"}
        written += 1
        print(f"  [{written:03d}/{len(pending)}] {out_path.name}")

    SYNCED_PATH.write_text(json.dumps(synced, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] 已写入 {written} 篇笔记，永久去重库现共 {len(synced)} 条 ID。")


if __name__ == "__main__":
    main()
