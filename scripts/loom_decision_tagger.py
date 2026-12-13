#!/usr/bin/env python3
"""
Loom Decision 1 Classifier, Priority Rater & Funnel Summarizer (`loom_decision_tagger.py`).

Uses `gemini-decision-1` (0 output tokens, calibrated probabilities) for:
  - `category`: 11-way `choice` classification
  - `priority`: 10-level `score` rating (mapped cleanly to integer 1..10)

Then applies a cost-effective Funnel Summarizer:
  - Priority 8..10 (High-Value): Generates a rich structured Chinese summary
    (核心论点 + 可落地方法/关键数据 + 局限/启示, 100-200 chars) via `gemini-3.5-flash`.
  - Priority 1..7 (Standard): Generates a concise Chinese title + 30-60 char summary
    via `gemini-flash-lite-latest`.
  - Translates non-Chinese X posts fluently when `needs_translation=true`.

Modes:
  --x-pending        Tag `~/.config/x-to-obsidian/pending_for_ai.json` -> `pending_ai_meta.json`
  --x-classify-only  Classify & score `pending_for_ai.json` with Decision 1 ONLY (no summary/title LLM calls)
  --clippings        Tag untagged notes in `Clippings/Web/` and `Clippings/Others/` (Obsidian Web Clipper)
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CONFIG_PATH = Path.home() / ".config/loom/config.json"
DB_PATH = Path.home() / ".cache/loom/index.db"
X_PENDING_IN = Path.home() / ".config/x-to-obsidian/pending_for_ai.json"
X_PENDING_OUT = Path.home() / ".config/x-to-obsidian/pending_ai_meta.json"
VAULT_ROOT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
CLIPPINGS_ROOT = VAULT_ROOT / "Clippings"

DECISION_MODEL = "gemini-decision-1"
FAST_SUMMARY_MODEL = "gemini-flash-lite-latest"
DEEP_SUMMARY_MODEL = "gemini-3.5-flash"

CATEGORY_CRITERIA = {
    "AI与Agent": "AI Agents, multi-agent orchestration, workflows, prompt engineering, Claude/Gemini/Codex/Orca usage.",
    "AI开发与开源": "Open-source AI repos, libraries, inference frameworks, kernels, coding tools, engineering tutorials.",
    "AI科研": "Machine learning papers, LLM architectures, scaling laws, training/RL theory, benchmarks, academic courses.",
    "AI行业动态": "AI company announcements, model releases, leadership interviews, industry trends and strategy.",
    "投资与交易": "Investing, stock/crypto trading, macroeconomics, quantitative strategies, financial analysis.",
    "商业与赚钱": "Startups, monetization, indie hacking, arbitrage, marketing, business models and growth.",
    "思考与成长": "Personal growth, cognitive frameworks, learning methods, productivity, philosophy and life reflections.",
    "产品与设计": "Product design, UI/UX, interaction craft, consumer apps and design systems.",
    "科普与视觉": "Science communication, 3D/Blender/visual art, creative generation, demos and aesthetics.",
    "工具与资源": "Software tools, scripts, hardware setups, curated resource lists and utilities.",
    "趣闻与杂谈": "Memes, humor, casual commentary, anecdotes and light entertainment.",
}

PRIORITY_CRITERIA = [
    "1: Pure spam, empty link, or irrelevant noise",
    "2: Meme, joke, or casual remark with minimal lasting value",
    "3: Very low-density opinion or brief status update",
    "4: Event teaser, brief announcement, or shallow link share",
    "5: Routine industry news or basic reference note",
    "6: Moderately useful news, light summary, or niche tip",
    "7: Good practical insight, solid tool, or useful thread",
    "8: High-value technical breakdown, strong open-source tool, or actionable guide",
    "9: Deep research paper, comprehensive engineering playbook, or rare firsthand insight",
    "10: Landmark paper, must-read foundational deep dive, or extraordinary actionable masterpiece",
]


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 60) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            err_txt = e.read().decode("utf-8", errors="ignore")
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2.5 * (attempt + 1)))
                continue
            raise RuntimeError(f"HTTP {e.code}: {err_txt[:300]}") from e
        except Exception as e:
            last_err = e
            time.sleep(min(15, 2 ** attempt))
    raise last_err or RuntimeError("HTTP request failed")


def classify_and_score_decision1(text_ctx: str, api_key: str) -> tuple[str, float, float, int]:
    """Return (category, priority_2dec_1_to_10, raw_score_1_to_10, input_tokens)."""
    payload = {
        "model": DECISION_MODEL,
        "input": text_ctx[:12000],
        "questions": {
            "category": {
                "type": "choice",
                "instructions": "Choose the single best category for this content.",
                "criteria": CATEGORY_CRITERIA,
            },
            "priority": {
                "type": "score",
                "instructions": (
                    "Rate the lasting knowledge and practical value of this content for an AI/LLM researcher "
                    "and builder from level 1 (lowest) to level 10 (highest)."
                ),
                "criteria": PRIORITY_CRITERIA,
            },
        },
    }
    res = http_post_json(
        "https://generativelanguage.googleapis.com/v1beta/decisions",
        payload,
        {"Content-Type": "application/json", "x-goog-api-key": api_key},
        timeout=30,
    )
    answers = res.get("answers", {})
    cat = str(answers.get("category", {}).get("choice") or "AI行业动态")
    if cat not in CATEGORY_CRITERIA:
        cat = "AI行业动态"
    # Decision 1 score is 0-indexed (0..9) for 10 levels -> shift to 1.00..10.00 (2 decimals)
    raw_s = max(1.0, min(10.0, float(answers.get("priority", {}).get("score", 4.0)) + 1.0))
    prio = round(raw_s, 2)
    in_tok = int(res.get("usage", {}).get("total_input_tokens", 0))
    return cat, prio, prio, in_tok


def generate_summary_and_meta(
    text_ctx: str,
    priority: float,
    api_key: str,
    is_article: bool = False,
    existing_title: str = "",
    needs_translation: bool = False,
) -> tuple[dict[str, str], int, int]:
    """Funnel summarizer: rich structured summary for priority >= 8, concise summary for <= 7."""
    is_deep = priority >= 8
    model = DEEP_SUMMARY_MODEL if is_deep else FAST_SUMMARY_MODEL

    summary_rule = (
        "深度结构化中文摘要（100~200字，单段紧凑排版，依次包含：【核心论点】、【关键方法/数据】、【局限或启示】）"
        if is_deep
        else "精炼中文摘要（30~60字）"
    )
    title_rule = (
        f"保留或微调原长文标题：{existing_title}"
        if (is_article and existing_title)
        else "提炼 10~24 字精准中文标题"
    )
    trans_rule = (
        '，"translation": "自然地道的中文意译（保留英文专有名词、模型名、代码、Prompt 与链接）"'
        if needs_translation
        else ""
    )

    prompt = (
        "请为以下内容生成 JSON 元数据（仅输出合法 JSON 对象，不要 Markdown 代码块）：\n"
        f'{{"title": "{title_rule}", "summary": "{summary_rule}"{trans_rule}}}\n\n'
        f"内容：\n{text_ctx[:10000]}"
    )
    res = http_post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.15,
                "maxOutputTokens": 1800 if (needs_translation or is_deep) else 400,
                "responseMimeType": "application/json",
            },
        },
        {"Content-Type": "application/json"},
        timeout=60,
    )
    usage = res.get("usageMetadata", {})
    in_tok = int(usage.get("promptTokenCount", 0))
    out_tok = int(usage.get("candidatesTokenCount", 0))
    raw_txt = "".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"]).strip()
    try:
        parsed = json.loads(raw_txt)
        if not isinstance(parsed, dict):
            parsed = {}
    except Exception:
        parsed = {}
    return parsed, in_tok, out_tok


def run_x_pending(api_key: str, workers: int = 5) -> dict[str, Any]:
    if not X_PENDING_IN.exists():
        print("  (no pending_for_ai.json found)")
        return {"processed": 0}
    items = json.loads(X_PENDING_IN.read_text(encoding="utf-8"))
    if not items:
        print("  (pending_for_ai.json is empty)")
        return {"processed": 0}

    results: dict[str, Any] = {}
    totals = {"d_in": 0, "g_in": 0, "g_out": 0, "high_prio": 0}

    def handle(it: dict[str, Any]) -> tuple[str, dict[str, Any], int, int, int]:
        tid = str(it["id"])
        is_art = bool(it.get("is_article"))
        ex_title = str(it.get("article_title") or it.get("title") or "").strip()
        needs_tr = bool(it.get("needs_translation"))
        ctx = f"Author: {it.get('author', '')}\nTitle: {ex_title}\nText:\n{it.get('text', '')}"
        cat, prio, _, d_tok = classify_and_score_decision1(ctx, api_key)
        meta, g_in, g_out = generate_summary_and_meta(
            ctx,
            priority=prio,
            api_key=api_key,
            is_article=is_art,
            existing_title=ex_title,
            needs_translation=needs_tr,
        )
        out = {
            "title": (meta.get("title") or ex_title or f"X 推文 {tid[-6:]}").strip(),
            "category": cat,
            "summary": (meta.get("summary") or "").strip(),
            "priority": prio,
        }
        if needs_tr and meta.get("translation"):
            out["translation"] = str(meta["translation"]).strip()
        return tid, out, d_tok, g_in, g_out

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(handle, it) for it in items]
        for fut in as_completed(futs):
            tid, out, d_tok, g_in, g_out = fut.result()
            results[tid] = out
            totals["d_in"] += d_tok
            totals["g_in"] += g_in
            totals["g_out"] += g_out
            if out["priority"] >= 8:
                totals["high_prio"] += 1

    X_PENDING_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [X-TAG] Tagged {len(results)} tweets ({totals['high_prio']} high-priority >=8) -> {X_PENDING_OUT}")
    return {"processed": len(results), **totals}


def run_x_classify_only(api_key: str, workers: int = 8) -> dict[str, Any]:
    """Classify & score pending X tweets using ONLY gemini-decision-1 (zero Flash/Pro summary calls)."""
    if not X_PENDING_IN.exists():
        print("  (no pending_for_ai.json found)")
        return {"processed": 0}
    items = json.loads(X_PENDING_IN.read_text(encoding="utf-8"))
    if not items:
        print("  (pending_for_ai.json is empty)")
        return {"processed": 0}

    existing_meta: dict[str, Any] = {}
    if X_PENDING_OUT.exists():
        try:
            loaded = json.loads(X_PENDING_OUT.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_meta = loaded
        except Exception:
            existing_meta = {}

    results: dict[str, Any] = dict(existing_meta)
    totals = {"d_in": 0, "high_prio": 0}

    def handle(it: dict[str, Any]) -> tuple[str, dict[str, Any], int]:
        tid = str(it["id"])
        ex_title = str(it.get("article_title") or it.get("title") or "").strip()
        ctx = f"Author: {it.get('author', '')}\nTitle: {ex_title}\nText:\n{it.get('text', '')}"
        cat, prio, _, d_tok = classify_and_score_decision1(ctx, api_key)

        prev = existing_meta.get(tid) if isinstance(existing_meta.get(tid), dict) else {}
        out: dict[str, Any] = {}
        if prev.get("title"):
            out["title"] = str(prev["title"]).strip()
        elif ex_title:
            out["title"] = ex_title
        if prev.get("translation"):
            out["translation"] = str(prev["translation"]).strip()
        elif it.get("translation"):
            out["translation"] = str(it["translation"]).strip()
        out["category"] = cat
        out["priority"] = prio
        return tid, out, d_tok

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(handle, it) for it in items]
        for fut in as_completed(futs):
            tid, out, d_tok = fut.result()
            results[tid] = out
            totals["d_in"] += d_tok
            if out["priority"] >= 8:
                totals["high_prio"] += 1

    X_PENDING_OUT.parent.mkdir(parents=True, exist_ok=True)
    X_PENDING_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  [X-CLASSIFY] Classified {len(items)} tweets with {DECISION_MODEL} "
        f"({totals['high_prio']} high-priority >=8) -> {X_PENDING_OUT}"
    )
    return {"processed": len(items), **totals}


def yaml_quote(s: str) -> str:
    s = (s or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{s}"'


def run_clippings_untagged(api_key: str, workers: int = 4) -> dict[str, Any]:
    """Auto-classify & rate untagged Obsidian Web Clipper notes in Clippings/Web & Clippings/Others."""
    scan_dirs = [CLIPPINGS_ROOT / "Web", CLIPPINGS_ROOT / "Others"]
    targets: list[Path] = []
    for d in scan_dirs:
        if not d.exists():
            continue
        for md in sorted(d.rglob("*.md")):
            raw = md.read_text(encoding="utf-8", errors="ignore")
            has_prio = False
            has_cat = False
            if raw.startswith("---\n"):
                end = raw.find("\n---", 4)
                if end != -1:
                    fm = raw[4:end]
                    has_prio = bool(re.search(r"^\s*priority:\s*\d+", fm, re.M))
                    has_cat = bool(re.search(r"^\s*category:\s*\S+", fm, re.M))
            if not (has_prio and has_cat):
                targets.append(md)

    if not targets:
        print("  [CLIPPINGS] No untagged notes in Clippings/Web or Clippings/Others.")
        return {"processed": 0}

    totals = {"processed": 0, "high_prio": 0, "d_in": 0, "g_in": 0, "g_out": 0}

    def handle_md(md: Path) -> tuple[str, int, int, int, int]:
        raw = md.read_text(encoding="utf-8", errors="ignore")
        title = md.stem
        body = raw
        fm = ""
        end_idx = -1
        if raw.startswith("---\n"):
            end_idx = raw.find("\n---", 4)
            if end_idx != -1:
                fm = raw[4:end_idx]
                body = raw[end_idx + 4 :]
                tm = re.search(r'^\s*title:\s*["\']?(.+?)["\']?\s*$', fm, re.M)
                if tm:
                    title = tm.group(1).strip()

        ctx = f"Title: {title}\n\n{body[:9000]}"
        cat, prio, _, d_tok = classify_and_score_decision1(ctx, api_key)
        meta, g_in, g_out = generate_summary_and_meta(
            ctx, priority=prio, api_key=api_key, is_article=True, existing_title=title
        )
        summary = (meta.get("summary") or "").strip()

        additions = []
        if not re.search(r"^\s*category:\s*\S+", fm, re.M):
            additions.append(f"category: {yaml_quote(cat)}")
        if not re.search(r"^\s*priority:\s*\d+", fm, re.M):
            additions.append(f"priority: {prio}")
        if summary and not re.search(r"^\s*summary:\s*\S+", fm, re.M):
            additions.append(f"summary: {yaml_quote(summary)}")

        if end_idx != -1:
            new_raw = raw[:end_idx] + ("\n" + "\n".join(additions) if additions else "") + raw[end_idx:]
        else:
            new_raw = "---\n" + "\n".join([f"title: {yaml_quote(title)}"] + additions) + "\n---\n\n" + raw

        if prio >= 8 and summary and "> [!info] AI 深度摘要" not in new_raw:
            new_raw = new_raw.rstrip() + f"\n\n> [!info] AI 深度摘要（{cat} · {prio}/10）\n> {summary}\n"

        md.write_text(new_raw, encoding="utf-8")
        return md.name, prio, d_tok, g_in, g_out

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(handle_md, md) for md in targets]
        for fut in as_completed(futs):
            name, prio, d_tok, g_in, g_out = fut.result()
            totals["processed"] += 1
            totals["d_in"] += d_tok
            totals["g_in"] += g_in
            totals["g_out"] += g_out
            if prio >= 8:
                totals["high_prio"] += 1
            print(f"  [CLIPPING] {name} -> priority={prio}/10")

    return totals


def run_rescore_all(api_key: str, workers: int = 10) -> dict[str, Any]:
    """Re-score ALL Clippings/ notes with gemini-decision-1 and sync SQLite metadata with zero re-embedding."""
    t0 = time.time()
    all_mds = sorted(CLIPPINGS_ROOT.rglob("*.md"))
    print(f"=== Rescoring {len(all_mds)} Clippings/ notes with {DECISION_MODEL} (workers={workers}) ===")

    lock = threading.Lock()
    dist: dict[int, int] = {i: 0 for i in range(1, 11)}
    high_items: list[dict[str, Any]] = []
    db_updates: list[tuple[str, int, int, int, str]] = []
    totals = {"processed": 0, "failed": 0, "d_in": 0}

    def handle_one(md: Path) -> None:
        try:
            raw = md.read_text(encoding="utf-8", errors="ignore")
            title = md.stem
            body = raw
            fm = ""
            end_idx = -1
            if raw.startswith("---\n"):
                end_idx = raw.find("\n---", 4)
                if end_idx != -1:
                    fm = raw[4:end_idx]
                    body = raw[end_idx + 4 :]
                    tm = re.search(r'^\s*title:\s*["\']?(.+?)["\']?\s*$', fm, re.M)
                    if tm:
                        title = tm.group(1).strip()

            ctx = f"Title: {title}\n\n{body[:10000]}"
            cat, prio, raw_s, d_tok = classify_and_score_decision1(ctx, api_key)

            # Surgically replace or insert priority (exact 2 decimals) & category in frontmatter
            prio_str = f"{prio:.2f}"
            if end_idx != -1:
                new_fm = fm
                if re.search(r"^\s*priority:.*$", new_fm, re.M):
                    new_fm = re.sub(r"^\s*priority:.*$", f"priority: {prio_str}", new_fm, count=1, flags=re.M)
                else:
                    new_fm = new_fm + f"\npriority: {prio_str}"
                if re.search(r"^\s*category:.*$", new_fm, re.M):
                    new_fm = re.sub(r"^\s*category:.*$", f"category: {yaml_quote(cat)}", new_fm, count=1, flags=re.M)
                else:
                    new_fm = new_fm + f"\ncategory: {yaml_quote(cat)}"
                new_raw = "---\n" + new_fm + raw[end_idx:]
            else:
                new_raw = f"---\ntitle: {yaml_quote(title)}\ncategory: {yaml_quote(cat)}\npriority: {prio_str}\n---\n\n" + raw

            md.write_text(new_raw, encoding="utf-8")
            st = md.stat()
            rel = md.relative_to(CLIPPINGS_ROOT).as_posix()

            bucket = max(1, min(10, int(round(prio))))
            with lock:
                totals["processed"] += 1
                totals["d_in"] += d_tok
                dist[bucket] = dist.get(bucket, 0) + 1
                db_updates.append((cat, prio, st.st_mtime_ns, st.st_size, rel))
                if prio >= 8.5:
                    high_items.append(
                        {
                            "priority": prio,
                            "raw_score": raw_s,
                            "category": cat,
                            "title": title,
                            "rel_path": rel,
                            "abs_path": str(md),
                        }
                    )
                done = totals["processed"]
                if done % 200 == 0 or done == len(all_mds):
                    usd = (totals["d_in"] / 1e6) * 0.10
                    print(
                        f"  [PROGRESS] {done}/{len(all_mds)} | >=9分: {len(high_items)} | "
                        f"tokens={totals['d_in']:,} (~${usd:.4f}, {time.time()-t0:.0f}s)",
                        flush=True,
                    )
        except Exception as e:
            with lock:
                totals["failed"] += 1
            print(f"  [WARN] Failed {md.name}: {e}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(handle_one, md) for md in all_mds]
        for fut in as_completed(futs):
            fut.result()

    # Sync SQLite docs metadata directly so zero re-embedding is triggered on next rag.sync()
    synced_db = 0
    if DB_PATH.exists() and db_updates:
        conn = sqlite3.connect(str(DB_PATH), timeout=30)
        with conn:
            conn.executemany(
                "UPDATE docs SET category = ?, priority = ?, mtime_ns = ?, file_size = ? WHERE rel_path = ?",
                db_updates,
            )
            synced_db = conn.total_changes
        conn.close()

    high_items.sort(key=lambda x: (x["raw_score"], x["priority"]), reverse=True)
    usd = (totals["d_in"] / 1e6) * 0.10
    report = {
        "processed": totals["processed"],
        "failed": totals["failed"],
        "db_metadata_synced": synced_db,
        "input_tokens": totals["d_in"],
        "cost_usd": round(usd, 4),
        "cost_cny": round(usd * 7.25, 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "distribution": {str(k): dist[k] for k in range(10, 0, -1)},
        "count_9_10": len(high_items),
        "count_8_plus": dist[10] + dist[9] + dist[8],
        "top_articles_9_10": high_items,
    }
    out_file = Path.home() / ".cache/loom/rescore_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [DONE] Saved full report -> {out_file}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Loom Decision 1 tagger & funnel summarizer")
    parser.add_argument("--x-pending", action="store_true", help="Tag X Likes pending_for_ai.json")
    parser.add_argument(
        "--x-classify-only",
        action="store_true",
        help="Classify & score pending_for_ai.json with Decision 1 only (skip summary/title generation)",
    )
    parser.add_argument("--clippings", action="store_true", help="Tag untagged Clippings/Web & Clippings/Others notes")
    parser.add_argument("--rescore-all", action="store_true", help="Re-score ALL Clippings/ notes with Decision 1")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker threads")
    args = parser.parse_args()

    cfg = load_config()
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        raise SystemExit("Missing gemini_api_key in ~/.config/loom/config.json")

    out: dict[str, Any] = {}
    if args.x_pending:
        out["x_pending"] = run_x_pending(api_key, workers=args.workers)
    if args.x_classify_only:
        out["x_classify_only"] = run_x_classify_only(api_key, workers=args.workers)
    if args.clippings:
        out["clippings"] = run_clippings_untagged(api_key, workers=args.workers)
    if args.rescore_all:
        rep = run_rescore_all(api_key, workers=args.workers)
        out["rescore_all"] = {k: v for k, v in rep.items() if k != "top_articles_9_10"}
    if not args.x_pending and not args.x_classify_only and not args.clippings and not args.rescore_all:
        parser.print_help()
        return

    print("TAGGER_JSON:" + json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
