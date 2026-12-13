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
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

CFG_DIR = Path.home() / ".config" / "x-to-obsidian"
PENDING_PATH = CFG_DIR / "pending_tweets.json"
DEFAULT_AI_META_PATH = CFG_DIR / "pending_ai_meta.json"
SYNCED_PATH = CFG_DIR / "synced_ids.json"

VAULT_ROOT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
OUT_NOTES_DIR = VAULT_ROOT / "Clippings" / "X"
OUT_ARTICLES_DIR = OUT_NOTES_DIR
OUT_ATTACH_DIR = VAULT_ROOT / "Attachments" / "x"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


def sanitize_filename(name: str, max_len: int = 48) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n]+', " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    if len(name) > max_len:
        name = name[:max_len].rstrip(" .,，。…")
    return name or "untitled"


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


def download_all_images(tid: str, urls: list[str], prefix: str = "") -> list[str]:
    if not urls:
        return []
    dst_dir = OUT_ATTACH_DIR / tid
    results: list[tuple[int, str]] = []
    tasks = []
    for idx, u in enumerate(urls, 1):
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
    out_path = out_dir / f"{base_stem}.md"
    if out_path.exists():
        try:
            existing = out_path.read_text(encoding="utf-8")
            if f'tweet_id: "{tid}"' not in existing:
                out_path = out_dir / f"{base_stem} ({tid[-5:]}).md"
        except Exception:
            out_path = out_dir / f"{base_stem} ({tid[-5:]}).md"
    return out_path


def fetch_fxtwitter_article(page_url: str) -> dict | None:
    """当 Likes 列表未返回 X-Article 正文时，通过公开 api.fxtwitter.com 补拉完整长文与封面图。"""
    m = re.search(r"(?:x\.com|twitter\.com)/([^/]+)/status/(\d+)", page_url or "")
    if not m:
        return None
    user, tid = m.group(1), m.group(2)
    api_url = f"https://api.fxtwitter.com/{user}/status/{tid}"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        art = data.get("tweet", {}).get("article")
        if not isinstance(art, dict):
            return None
        blocks = (art.get("content") or {}).get("blocks") or []
        full_lines = []
        for b in blocks:
            btype = b.get("type", "unstyled")
            btxt = (b.get("text") or "").strip()
            if not btxt:
                continue
            if btype == "header-one":
                full_lines.append(f"## {btxt}")
            elif btype == "header-two":
                full_lines.append(f"### {btxt}")
            elif btype == "blockquote":
                full_lines.append(f"> {btxt}")
            elif btype in ("unordered-list-item", "ordered-list-item"):
                full_lines.append(f"- {btxt}")
            else:
                full_lines.append(btxt)
        cover = (art.get("cover_media") or {}).get("media_info", {}).get("original_img_url", "")
        return {
            "title": art.get("title", ""),
            "cover_url": cover,
            "full_text": "\n\n".join(full_lines),
        }
    except Exception:
        return None


def write_article(tweet: dict, ai: dict) -> dict | None:
    art = tweet.get("article")
    if not art:
        return None
    if not art.get("full_text"):
        fx = fetch_fxtwitter_article(tweet.get("url", ""))
        if fx and fx.get("full_text"):
            art = dict(art)
            art["full_text"] = fx["full_text"]
            if not art.get("cover_url") and fx.get("cover_url"):
                art["cover_url"] = fx["cover_url"]
            if not art.get("title") and fx.get("title"):
                art["title"] = fx["title"]
    if not art.get("full_text"):
        return None
    art_id = art["article_id"]
    title = art.get("title") or ai.get("title") or "X Article"
    published = tweet["published"]
    saved = tweet["saved"]
    author = tweet["author"]
    page_url = tweet["url"]
    category = ai.get("category", "长文归档")
    priority = ai.get("priority", 7)

    cover_rel = None
    if art.get("cover_url"):
        imgs = download_all_images(art_id, [art["cover_url"]])
        if imgs:
            cover_rel = imgs[0]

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
        f"priority: {priority}",
        "read: false",
        "star: false",
        "has_video: false",
    ]
    if cover_line:
        fm_lines.append(cover_line)
    fm_lines.extend(["cssclasses:", "  - x-clipping", "tags:", "  - clippings/x-article", "---"])
    frontmatter = "\n".join(fm_lines)

    header = f"# {title}\n\n> **作者**：{author} · **发布**：{published} · [查看原帖]({page_url})\n"

    parts = []
    if tweet.get("text"):
        lead = "\n".join(f"> {ln}" if ln.strip() else ">" for ln in tweet["text"].splitlines())
        parts.append(f"> [!quote]- 原推导语（点击展开）\n{lead}")
    if cover_rel:
        parts.append(f"![[{cover_rel}]]")
    parts.append(art["full_text"])

    OUT_ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    base_stem = f"{published or saved} - {sanitize_filename(title, 48)}"
    out_path = unique_out_path(OUT_ARTICLES_DIR, base_stem, art_id)
    out_path.write_text(f"{frontmatter}\n\n{header}\n" + "\n\n".join(parts) + "\n", encoding="utf-8")
    return {
        "article_id": art_id,
        "rel_path": f"Clippings/X/{out_path.stem}",
        "cover": cover_rel,
        "title": title,
    }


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

    title = ai.get("title") or (linked_art["title"] if linked_art else sanitize_filename(tweet["text"], 32))
    category = ai.get("category", "待分类")
    priority = ai.get("priority", 5)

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
            card.append(f"> {tweet['article']['preview']}")
        card.append(f"> 👉 [[{linked_art['rel_path']}|📖 打开本地完整长文]] · [X 原文]({page_url})")
        body_parts.append("\n".join(card))
    elif tweet.get("article"):
        art = tweet["article"]
        card = [f"> [!abstract] X 长文 · {art.get('title', 'X Article')}"]
        if art.get("preview"):
            card.append(f"> {art['preview']}")
        card.append(f"> [阅读原文]({page_url})")
        body_parts.append("\n".join(card))

    # 如果有引用推文，把引用推文及其图片/视频完整放进 Callout 内部
    q = tweet.get("quote")
    if q:
        q_imgs = download_all_images(tid, q.get("images") or [], prefix="q_")
        qlines = [f"> [!quote] 引用推文 · {q.get('author', '引用推文')}"]
        if q.get("text"):
            for ln in q["text"].splitlines():
                qlines.append(f"> {ln}" if ln.strip() else ">")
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
    if translation and orig_text:
        lang_code = tweet.get("lang") or "原文"
        lang_names = {"en": "英文", "ja": "日语", "es": "西班牙语", "fr": "法语", "de": "德语", "pt": "葡萄牙语", "ko": "韩语"}
        lang_label = lang_names.get(lang_code, lang_code)
        orig_lines = []
        for ln in orig_text.splitlines():
            s = re.sub(r"^>\s*\[![^\]]+\]-?\s*", "【引用】", ln.rstrip())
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
        f"priority: {priority}",
        "read: false",
        "star: false",
        f"has_video: {'true' if has_video else 'false'}",
    ]
    if cover_val:
        fm_lines.append(f"cover: {cover_val}")
    fm_lines.extend(["cssclasses:", "  - x-clipping", "tags:", "  - clippings/x", "---"])
    frontmatter = "\n".join(fm_lines)

    header = f"# {title}\n\n> **作者**：{author} · **发布**：{published} · [查看原帖]({page_url})\n"

    OUT_NOTES_DIR.mkdir(parents=True, exist_ok=True)
    base_stem = f"{published or saved} - {sanitize_filename(title, 48)}"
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
