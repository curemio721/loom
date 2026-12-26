#!/usr/bin/env python3
"""
Loom Decision 1 Classifier, Priority Rater & Funnel Summarizer (`loom_decision_tagger.py`).

Uses `gemini-decision-1` (0 output tokens, calibrated probabilities) for:
  - `category`: 8-way `choice` classification
  - `priority`: 10-level `score` rating (mapped cleanly to integer 1..10)

Then applies a cost-effective Funnel Summarizer:
  - Priority 8..10 (High-Value): Generates a rich structured Chinese summary
    (核心论点 + 可落地方法/关键数据 + 局限/启示, 100-200 chars) via `gemini-3.5-flash`.
  - Priority 1..7 (Standard): Generates a concise Chinese title + 30-60 char summary
    via `gemini-flash-lite-latest`.
  - Translates non-Chinese X posts fluently when `needs_translation=true`.

Modes:
  --x-pending        [DISABLED] X Likes Decision 1 / Flash scoring is disabled (no-op)
  --x-classify-only  [DISABLED] X Likes Decision 1 scoring is disabled (no-op)
  --clippings        [DISABLED] Clippings/ Decision 1 tagging is disabled (no-op)
  --rescore-all      [DISABLED] Clippings/ Decision 1 rescoring is disabled (no-op)
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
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
    "Agent 与开发实战": (
        "Methods and workflows for building with AI and software: Orca/Claude Code/Codex/Agy multi-agent collaboration, "
        "vibe coding, prompt and skill engineering, local LLM deployment/tuning, software engineering practices."
    ),
    "开源项目与好物工具": (
        "Ready-to-use tools and resources: new GitHub open-source repos, useful apps/plugins/websites/APIs, "
        "hardware gadgets (ESP32, e-ink, Linux tablets), VPS/network/Colab compute tips, booklists and resource collections."
    ),
    "模型原理与科研": (
        "Model internals and research: architectures and inference (Transformer, KV-Cache, JEPA, scaling laws, post-training, RL), "
        "paper deep dives, training algorithms, math/CS/science foundations and breakthroughs, academic courses."
    ),
    "商业与行业风向": (
        "Industry and business: new model/product launches, benchmarks and comparisons, big-tech moves and interviews, "
        "indie hacking monetization, one-person companies, SaaS pricing, marketing growth and startup/funding cases."
    ),
    "量化与投资理财": (
        "Quant and personal finance: trading strategies, market making, backtesting and financial data sources, "
        "equities/crypto/market analysis, macro views, banking/cards/account finance."
    ),
    "认知与个人成长": (
        "Cognition and personal growth: learning and memory mechanisms, English/language acquisition, focus and brain science, "
        "mental models, habit building, personal workflows, career/interpersonal wisdom and reflections."
    ),
    "视觉与审美设计": (
        "Visual craft and aesthetics: illustration, sketching, drawing practice, lighting and color inspiration, "
        "3D modeling/rendering, photography composition, typography, high-craft UI motion and product visual design."
    ),
    "科普与生活趣闻": (
        "Popular science and everyday curiosities: physics/biology/history/society trivia, cool demos "
        "(FSD saves, robotics, fun AI demos), wholesome comics, pets, travel/food and light banter/memes."
    ),
}

DEFAULT_CATEGORY = "科普与生活趣闻"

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
    cat = str(answers.get("category", {}).get("choice") or DEFAULT_CATEGORY)
    if cat not in CATEGORY_CRITERIA:
        cat = DEFAULT_CATEGORY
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


def run_x_pending(api_key: str = "", workers: int = 5) -> dict[str, Any]:
    """Disabled: X Likes no longer calls gemini-decision-1 or Flash API for priority/title/summary."""
    print("  [X-TAG] Disabled: X Likes scoring (gemini-decision-1 / Flash) is turned off; skipping.")
    return {"processed": 0, "disabled": True, "reason": "x_likes_scoring_disabled"}


def run_x_classify_only(api_key: str = "", workers: int = 8) -> dict[str, Any]:
    """Disabled: X Likes no longer calls gemini-decision-1 for priority/category scoring."""
    print("  [X-CLASSIFY] Disabled: X Likes Decision 1 scoring is turned off; skipping.")
    return {"processed": 0, "disabled": True, "reason": "x_likes_scoring_disabled"}


def yaml_quote(s: str) -> str:
    s = (s or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{s}"'


def run_clippings_untagged(api_key: str = "", workers: int = 4) -> dict[str, Any]:
    """Disabled no-op: Clippings/ gemini-decision-1 tagging and priority writes are disabled."""
    print("  [CLIPPINGS] Disabled: gemini-decision-1 tagging for Clippings/ is disabled (no-op).")
    return {"processed": 0, "disabled": True}


def run_rescore_all(api_key: str = "", workers: int = 10) -> dict[str, Any]:
    """Disabled no-op: Clippings/ gemini-decision-1 rescoring and priority writes are disabled."""
    print("  [RESCORE] Disabled: gemini-decision-1 rescoring for Clippings/ is disabled (no-op).")
    return {"processed": 0, "disabled": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Loom Decision 1 tagger & funnel summarizer")
    parser.add_argument(
        "--x-pending",
        action="store_true",
        help="(Disabled no-op) X Likes Decision 1 / Flash scoring is disabled",
    )
    parser.add_argument(
        "--x-classify-only",
        action="store_true",
        help="(Disabled no-op) X Likes Decision 1 scoring is disabled",
    )
    parser.add_argument(
        "--clippings",
        action="store_true",
        help="(Disabled no-op) Tagging Clippings/ notes with Decision 1 is disabled",
    )
    parser.add_argument(
        "--rescore-all",
        action="store_true",
        help="(Disabled no-op) Rescoring Clippings/ notes with Decision 1 is disabled",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker threads")
    args = parser.parse_args()

    if not args.x_pending and not args.x_classify_only and not args.clippings and not args.rescore_all:
        parser.print_help()
        return

    api_key = ""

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

    print("TAGGER_JSON:" + json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
