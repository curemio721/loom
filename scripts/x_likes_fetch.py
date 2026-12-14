#!/usr/bin/env python3
"""
X (Twitter) Likes 后台增量拉取脚本（无需打开 Chrome，支持永久去重）
用法:
  python3 x_likes_fetch.py [--max-items 200] [--full-scan] [--stop-after-seen 10]
"""

import argparse
import html as html_lib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import x_markdown as xm  # noqa: E402

ARTICLE_FIELD_TOGGLES = {
    "withArticleRichContentState": True,
    "withArticlePlainText": False,
    "withGrokAnalyze": False,
    "withDisallowedReplyControls": False,
}

CFG_DIR = Path.home() / ".config" / "x-to-obsidian"
COOKIES_PATH = CFG_DIR / "cookies.json"
SYNCED_PATH = CFG_DIR / "synced_ids.json"
API_CACHE_PATH = CFG_DIR / "graphql_api_cache.json"
PENDING_PATH = CFG_DIR / "pending_tweets.json"
PENDING_AI_INPUT_PATH = CFG_DIR / "pending_for_ai.json"

BEARER_TOKEN = (
    "AAAAAAAAAAAAAAAAAAAAANRILgAAAAAAnNwIzUejRCOuH5E6I8xnZz4puTs%3D"
    "1Zv7ttfk8LF81IUq16cHjhLTvJu4FA33AGWWjCpTnA"
)
API_DOC_URL = "https://raw.githubusercontent.com/fa0311/TwitterInternalAPIDocument/master/docs/json/API.json"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def load_cookies() -> dict:
    if not COOKIES_PATH.exists():
        CFG_DIR.mkdir(parents=True, exist_ok=True)
        COOKIES_PATH.write_text(
            json.dumps({"auth_token": "", "ct0": "", "user_id": "", "screen_name": ""}, indent=2),
            encoding="utf-8",
        )
        os.chmod(COOKIES_PATH, 0o600)
        print(f"[ERROR] 请先在 {COOKIES_PATH} 中填入你的 X auth_token 和 ct0 Cookie。")
        sys.exit(2)
    data = json.loads(COOKIES_PATH.read_text(encoding="utf-8"))
    if not data.get("auth_token") or not data.get("ct0"):
        print(f"[ERROR] {COOKIES_PATH} 中缺少 auth_token 或 ct0。")
        sys.exit(2)
    return data


def load_graphql_registry(force_refresh: bool = False) -> dict:
    if not force_refresh and API_CACHE_PATH.exists():
        age = time.time() - API_CACHE_PATH.stat().st_mtime
        if age < 86400:
            try:
                return json.loads(API_CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
    req = urllib.request.Request(API_DOC_URL, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    slim = {
        k: data["graphql"][k]
        for k in ("Likes", "UserByScreenName", "Viewer", "TweetResultByRestId")
        if k in data.get("graphql", {})
    }
    API_CACHE_PATH.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    return slim


def x_get(url: str, cookies: dict, timeout: int = 20) -> dict:
    headers = {
        "Authorization": f"Bearer {BEARER_TOKEN}",
        "Cookie": f"auth_token={cookies['auth_token']}; ct0={cookies['ct0']}",
        "x-csrf-token": cookies["ct0"],
        "x-twitter-active-user": "yes",
        "x-twitter-auth-type": "OAuth2Session",
        "x-twitter-client-language": "zh-cn",
        "User-Agent": UA,
        "Accept": "*/*",
        "Referer": "https://x.com/",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_user_id(cookies: dict, registry: dict) -> str:
    if cookies.get("user_id"):
        return str(cookies["user_id"])

    op = registry["Viewer"]
    params = urllib.parse.urlencode(
        {
            "variables": json.dumps({"withCommunitiesMemberships": True}, separators=(",", ":")),
            "features": json.dumps(op.get("features", {}), separators=(",", ":")),
        }
    )
    data = x_get(f"{op['url']}?{params}", cookies)
    res = data.get("data", {}).get("viewer", {}).get("user_results", {}).get("result", {})
    uid = res.get("rest_id")
    screen_name = (res.get("core") or {}).get("screen_name") or (res.get("legacy") or {}).get("screen_name") or ""
    if not uid:
        raise RuntimeError("无法通过 Viewer GraphQL 获取 user_id，请检查 Cookie 是否有效。")
    cookies["user_id"] = str(uid)
    if screen_name:
        cookies["screen_name"] = screen_name
    COOKIES_PATH.write_text(json.dumps(cookies, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(COOKIES_PATH, 0o600)
    print(f"[INFO] 已识别账号 @{screen_name} (user_id={uid})")
    return str(uid)


def unwrap_tweet(obj: dict | None) -> dict | None:
    if not isinstance(obj, dict):
        return None
    t = obj.get("result", obj)
    if not isinstance(t, dict):
        return None
    if t.get("__typename") == "TweetWithVisibilityResults" and isinstance(t.get("tweet"), dict):
        t = t["tweet"]
    if t.get("__typename") in ("TweetTombstone", "TweetUnavailable"):
        return None
    if not t.get("rest_id") and not t.get("legacy"):
        return None
    return t


def parse_created_at(s: str) -> str:
    if not s:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        return parsedate_to_datetime(s).strftime("%Y-%m-%d")
    except Exception:
        return s[:10]


def expand_tco_urls(text: str, entities: dict, richtext: dict | None = None) -> str:
    return xm.expand_and_unescape_tweet_text(text, entities, richtext)


def extract_media(legacy: dict) -> tuple[list[str], list[dict]]:
    images: list[str] = []
    videos: list[dict] = []
    ext = legacy.get("extended_entities") or legacy.get("entities") or {}
    for m in ext.get("media", []) or []:
        mtype = m.get("type")
        if mtype == "photo":
            url = m.get("media_url_https")
            if url:
                images.append(url)
        elif mtype in ("video", "animated_gif"):
            variants = (m.get("video_info") or {}).get("variants") or []
            mp4s = [v for v in variants if v.get("content_type") == "video/mp4" and v.get("url")]
            mp4s.sort(key=lambda x: x.get("bitrate", 0), reverse=True)
            if mp4s:
                videos.append(
                    {
                        "url": mp4s[0]["url"],
                        "thumbnail_url": m.get("media_url_https", ""),
                    }
                )
    return images, videos


def fetch_full_tweet_for_article(
    tid: str,
    page_url: str,
    cookies: dict | None = None,
    registry: dict | None = None,
) -> dict | None:
    """补拉包含完整 content_state 与 media_entities 的推文节点（优先 GraphQL TweetResultByRestId，回退 fxtwitter）。"""
    if cookies and registry and "TweetResultByRestId" in registry and tid:
        op = registry["TweetResultByRestId"]
        params = urllib.parse.urlencode(
            {
                "variables": json.dumps(
                    {"tweetId": str(tid), "withCommunity": False, "includePromotedContent": False, "withVoice": False},
                    separators=(",", ":"),
                ),
                "features": json.dumps(op.get("features", {}), separators=(",", ":")),
                "fieldToggles": json.dumps(ARTICLE_FIELD_TOGGLES, separators=(",", ":")),
            }
        )
        try:
            data = x_get(f"{op['url']}?{params}", cookies)
            tw = unwrap_tweet(data.get("data", {}).get("tweetResult"))
            art_res = (tw.get("article") or {}).get("article_results", {}).get("result") if tw else None
            gql_has_blocks = isinstance(art_res, dict) and bool((art_res.get("content_state") or {}).get("blocks"))
            if gql_has_blocks and art_res.get("media_entities") is not None:
                return tw
        except Exception:
            tw = None
            gql_has_blocks = False
    else:
        tw = None
        gql_has_blocks = False

    m = re.search(r"(?:x\.com|twitter\.com)/([^/]+)/status/(\d+)", page_url or "")
    if m:
        api_url = f"https://api.fxtwitter.com/{m.group(1)}/status/{m.group(2)}"
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=12) as resp:
                fx = json.loads(resp.read().decode("utf-8"))
            art = fx.get("tweet", {}).get("article")
            if isinstance(art, dict) and (art.get("content") or {}).get("blocks"):
                return {
                    "article": {
                        "article_results": {
                            "result": {
                                "rest_id": str(art.get("id") or tid),
                                "title": art.get("title", ""),
                                "preview_text": art.get("preview_text", ""),
                                "cover_media": art.get("cover_media") or {},
                                "content_state": art.get("content") or {},
                                "media_entities": art.get("media_entities") or [],
                            }
                        }
                    }
                }
        except Exception:
            pass
    return tw if gql_has_blocks else None


def extract_article(
    tweet: dict,
    page_url: str = "",
    cookies: dict | None = None,
    registry: dict | None = None,
) -> dict | None:
    art_res = (tweet.get("article") or {}).get("article_results", {}).get("result")
    if not isinstance(art_res, dict) or not art_res.get("rest_id"):
        return None
    art_id = f"article_{art_res['rest_id']}"

    cs = art_res.get("content_state")
    me = art_res.get("media_entities")
    # Likes GraphQL 常省略 content_state 或 media_entities，按需用 TweetResultByRestId / fxtwitter 补齐
    if (not cs or not cs.get("blocks") or me is None) and (cookies or page_url):
        tid = str(tweet.get("rest_id") or (tweet.get("legacy") or {}).get("id_str") or "")
        full_tw = fetch_full_tweet_for_article(tid, page_url, cookies, registry)
        if full_tw:
            full_art = (full_tw.get("article") or {}).get("article_results", {}).get("result")
            if isinstance(full_art, dict):
                art_res = full_art
                cs = art_res.get("content_state")
                me = art_res.get("media_entities")

    title = html_lib.unescape(art_res.get("title", "") or "")
    preview = html_lib.unescape(art_res.get("preview_text", "") or "")
    cover = (
        (art_res.get("cover_media") or {})
        .get("media_info", {})
        .get("original_img_url", "")
    )
    rendered = xm.render_article_content(cs, me)
    return {
        "article_id": art_id,
        "title": title,
        "preview": preview,
        "cover_url": cover,
        "content_state": cs or {},
        "media_entities": me or [],
        "has_video": rendered["has_video"],
        "full_text": rendered["markdown"],
    }


def parse_tweet_node(
    tweet: dict,
    include_quote: bool = True,
    cookies: dict | None = None,
    registry: dict | None = None,
) -> dict:
    legacy = tweet.get("legacy") or {}
    tid = str(tweet.get("rest_id") or legacy.get("id_str") or "")
    user_res = (tweet.get("core") or {}).get("user_results", {}).get("result", {})
    user_legacy = user_res.get("legacy") or {}
    user_core = user_res.get("core") or {}
    name = user_legacy.get("name") or user_core.get("name") or ""
    screen_name = user_legacy.get("screen_name") or user_core.get("screen_name") or ""
    author = f"{name} (@{screen_name})" if screen_name else name
    page_url = f"https://x.com/{screen_name}/status/{tid}" if screen_name and tid else ""
    published = parse_created_at(legacy.get("created_at", ""))

    # 优先读取 Note Tweet（长推文完整正文 + richtext 加粗/斜体）
    note_res = (tweet.get("note_tweet") or {}).get("note_tweet_results", {}).get("result")
    if isinstance(note_res, dict) and note_res.get("text"):
        raw_text = note_res["text"]
        entities = note_res.get("entity_set") or legacy.get("entities") or {}
        richtext = note_res.get("richtext")
    else:
        raw_text = legacy.get("full_text") or ""
        entities = legacy.get("entities") or {}
        richtext = None
    text = expand_tco_urls(raw_text, entities, richtext)

    images, videos = extract_media(legacy)
    article = extract_article(tweet, page_url=page_url, cookies=cookies, registry=registry)

    quote = None
    if include_quote:
        q_node = unwrap_tweet(tweet.get("quoted_status_result"))
        if q_node:
            quote = parse_tweet_node(q_node, include_quote=False, cookies=cookies, registry=registry)

    return {
        "tweet_id": tid,
        "author": author,
        "screen_name": screen_name,
        "url": page_url,
        "published": published,
        "saved": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "lang": legacy.get("lang", ""),
        "text": text,
        "images": images,
        "videos": videos,
        "quote": quote,
        "article": article,
    }


def fetch_likes(max_items: int, full_scan: bool, stop_after_seen: int, stop_on_source: str | None = None):
    cookies = load_cookies()
    registry = load_graphql_registry()
    user_id = resolve_user_id(cookies, registry)

    synced = json.loads(SYNCED_PATH.read_text(encoding="utf-8")) if SYNCED_PATH.exists() else {}
    op = registry["Likes"]

    cursor = None
    fetched_new: list[dict] = []
    seen_in_run: set[str] = set()
    consecutive_seen = 0
    total_scanned = 0
    page = 0

    while total_scanned < max_items:
        page += 1
        variables = {
            "userId": user_id,
            "count": 20,
            "includePromotedContent": False,
            "withClientEventToken": False,
            "withBirdwatchNotes": False,
            "withVoice": True,
        }
        if cursor:
            variables["cursor"] = cursor

        params = urllib.parse.urlencode(
            {
                "variables": json.dumps(variables, separators=(",", ":")),
                "features": json.dumps(op.get("features", {}), separators=(",", ":")),
                "fieldToggles": json.dumps(ARTICLE_FIELD_TOGGLES, separators=(",", ":")),
            }
        )
        url = f"{op['url']}?{params}"

        try:
            data = x_get(url, cookies)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"[WARN] 触发速率限制 (429)，已安全停止。本次已抓取 {len(fetched_new)} 条新推文。")
                break
            if e.code in (401, 403):
                print(f"[ERROR] Cookie 已失效或权限不足 (HTTP {e.code})，请更新 {COOKIES_PATH}")
                sys.exit(3)
            if e.code in (400, 404) and page == 1:
                print("[INFO] 检测到 GraphQL queryId 可能已更新，正在刷新注册表重试...")
                registry = load_graphql_registry(force_refresh=True)
                op = registry["Likes"]
                url = f"{op['url']}?{params}"
                data = x_get(url, cookies)
            else:
                raise

        instructions = (
            data.get("data", {})
            .get("user", {})
            .get("result", {})
            .get("timeline", {})
            .get("timeline", {})
            .get("instructions", [])
        )
        # 兼容 timeline_v2 路径
        if not instructions:
            instructions = (
                data.get("data", {})
                .get("user", {})
                .get("result", {})
                .get("timeline_v2", {})
                .get("timeline", {})
                .get("instructions", [])
            )

        entries = []
        for inst in instructions:
            if inst.get("type") == "TimelineAddEntries":
                entries.extend(inst.get("entries", []))

        next_cursor = None
        page_tweets = 0
        for entry in entries:
            content = entry.get("content", {})
            etype = content.get("entryType")
            if etype == "TimelineTimelineCursor" and content.get("cursorType") == "Bottom":
                next_cursor = content.get("value")
                continue
            item_content = content.get("itemContent", {})
            if item_content.get("itemType") != "TimelineTweet":
                continue

            tw = unwrap_tweet(item_content.get("tweet_results"))
            if not tw:
                continue
            tid = str(tw.get("rest_id") or (tw.get("legacy") or {}).get("id_str") or "")
            if not tid or tid in seen_in_run:
                continue
            seen_in_run.add(tid)
            page_tweets += 1
            total_scanned += 1

            if tid in synced:
                rec = synced.get(tid) or {}
                src_match = (stop_on_source is None) or (rec.get("source") == stop_on_source)
                if src_match:
                    consecutive_seen += 1
                    if not full_scan and consecutive_seen >= stop_after_seen:
                        print(f"[INFO] 连续遇到 {consecutive_seen} 条已同步记录（source={stop_on_source or 'any'}），增量抓取提前结束。")
                        next_cursor = None
                        break
            else:
                consecutive_seen = 0
                parsed = parse_tweet_node(tw, cookies=cookies, registry=registry)
                fetched_new.append(parsed)

            if total_scanned >= max_items:
                break

        print(f"  Page {page}: scanned={page_tweets}, total_scanned={total_scanned}, new={len(fetched_new)}")
        if not next_cursor or page_tweets == 0:
            break
        cursor = next_cursor
        time.sleep(random.uniform(2.0, 3.8))

    PENDING_PATH.write_text(json.dumps(fetched_new, ensure_ascii=False, indent=2), encoding="utf-8")

    # 输出精简版供 AI 打标
    ai_input = []
    for t in fetched_new:
        q_preview = ""
        if t.get("quote"):
            q_preview = f" [引用 {t['quote']['author']}: {t['quote']['text'][:160]}]"
        art_preview = ""
        if t.get("article"):
            art_preview = f" [长文: {t['article']['title']} | {t['article']['preview'][:160]}]"
        lang = t.get("lang", "")
        # 除中文与无文字类型外（含英文、日语、欧语等），全部触发顺手翻译
        needs_translation = bool(lang and lang not in ("zh", "und", "zxx", "qme", "qht"))
        ai_input.append(
            {
                "id": t["tweet_id"],
                "is_article": bool(t.get("article") and t["article"].get("full_text")),
                "author": t["author"],
                "published": t["published"],
                "lang": lang,
                "needs_translation": needs_translation,
                "title": t["article"]["title"] if t.get("article") else "",
                "text": (t["text"] if needs_translation else t["text"][:360]) + q_preview + art_preview,
                "has_video": bool(t["videos"] or (t.get("quote") and t["quote"]["videos"])),
                "img_count": len(t["images"]),
            }
        )
    PENDING_AI_INPUT_PATH.write_text(json.dumps(ai_input, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] 共扫描 {total_scanned} 条 Likes，发现 {len(fetched_new)} 条新推文。")
    print(f"  原始数据: {PENDING_PATH}")
    print(f"  AI 打标输入: {PENDING_AI_INPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="增量抓取 X Likes 到本地待处理队列")
    parser.add_argument("--max-items", type=int, default=200, help="单次最多扫描条数（默认 200）")
    parser.add_argument("--full-scan", action="store_true", help="跳过连续已同步提前终止，完整扫描至 max-items")
    parser.add_argument("--stop-after-seen", type=int, default=10, help="增量模式连续遇到 N 条已存在即停止")
    parser.add_argument("--stop-on-source", type=str, default=None, help="仅当已存在记录的 source 匹配该值时才触发提前停止")
    args = parser.parse_args()
    fetch_likes(args.max_items, args.full_scan, args.stop_after_seen, args.stop_on_source)
