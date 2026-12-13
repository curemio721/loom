#!/usr/bin/env python3
"""
Loom Multimodal Image Enrichment Pipeline (`loom_enrich_images.py`).

Two-stage cost-optimized multimodal pipeline for Obsidian `Clippings/`:
  Stage 1 (`gemini-decision-1`):
    - Downscales note images in-memory to 512px thumbnails and asks a single
      multi-question `POST /v1beta/decisions` call per note (`noul` yes/no)
      to filter out decorative photos, memes, avatars, and scenery.
  Stage 2 (`gemini-flash-lite-latest`):
    - For kept informational images only, extracts concise structured text/OCR/
      diagram insights (preserving English terms, code, formulas, numbers) and
      appends them as a collapsed Obsidian Callout at the bottom of the note:
        `> [!abstract]- Loom 视觉解析（共 N 张干货图）`
    - Marks `loom_img_enriched: true` in frontmatter so notes are never re-processed.
  Stage 3 (`loom-rag` incremental sync):
    - Automatically re-chunks & re-indexes enriched notes into both
      `gemini-embedding-2` vector index and SQLite FTS5 keyword index.

Usage:
  /Users/shen/Projects/loom/loom-rag/.venv/bin/python /Users/shen/Projects/loom/scripts/loom_enrich_images.py [--limit N] [--workers 6] [--threshold 0.55] [--no-sync]
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pymupdf

LOOM_REPO = Path(__file__).resolve().parent.parent
RAG_DIR = LOOM_REPO / "loom-rag"
CONFIG_PATH = Path.home() / ".config/loom/config.json"
VAULT_ROOT = Path("/Users/shen/Library/Mobile Documents/iCloud~md~obsidian/Documents/markdown")
CLIPPINGS_ROOT = VAULT_ROOT / "Clippings"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic"}

DECISION_MODEL = "gemini-decision-1"
VISION_MODEL = "gemini-flash-lite-latest"

# Pricing (USD per 1M tokens, paid tier)
PRICE_DECISION_IN = 0.10
PRICE_FLASH_LITE_IN = 0.10
PRICE_FLASH_LITE_OUT = 0.40
USD_TO_CNY = 7.25


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {}


def build_image_index(vault: Path) -> dict[str, Path]:
    """Map both vault-relative POSIX paths and basenames to local image files."""
    idx: dict[str, Path] = {}
    for root_dir in [vault / "Attachments", vault / "Clippings"]:
        if not root_dir.exists():
            continue
        for fp in root_dir.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                rel = fp.relative_to(vault).as_posix()
                idx[rel] = fp
                idx[rel.lower()] = fp
                idx.setdefault(fp.name, fp)
                idx.setdefault(fp.name.lower(), fp)
    return idx


def resolve_image_path(ref: str, md_path: Path, vault: Path, img_idx: dict[str, Path]) -> Path | None:
    clean = ref.strip().split("|")[0].split("#")[0].strip()
    if not clean or clean.startswith("http"):
        return None
    if Path(clean).suffix.lower() not in IMG_EXTS:
        return None
    for cand in (
        vault / clean,
        md_path.parent / clean,
        img_idx.get(clean),
        img_idx.get(clean.lower()),
        img_idx.get(Path(clean).name),
        img_idx.get(Path(clean).name.lower()),
    ):
        if cand is not None and cand.exists() and cand.is_file():
            return cand
    return None


def render_jpeg_b64(img_path: Path, max_side: int = 512, quality: int = 75) -> str | None:
    """Decode and resize any image to compact RGB JPEG base64 via PyMuPDF."""
    try:
        doc = pymupdf.open(str(img_path))
        if len(doc) == 0:
            doc.close()
            return None
        page = doc[0]
        rect = page.rect
        longest = max(rect.width, rect.height, 1.0)
        scale = min(1.0, max_side / longest)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        jpg_bytes = pix.tobytes("jpeg", jpg_quality=quality)
        doc.close()
        return base64.b64encode(jpg_bytes).decode("ascii")
    except Exception:
        # Fallback: send raw bytes if already small JPEG/PNG
        try:
            raw = img_path.read_bytes()
            if len(raw) <= 2_000_000:
                return base64.b64encode(raw).decode("ascii")
        except Exception:
            pass
        return None


def http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 60) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(6):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            err_txt = e.read().decode("utf-8", errors="ignore")
            if e.code in (429, 500, 502, 503, 504):
                wait_s = min(45, 2.5 * (attempt + 1))
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {e.code}: {err_txt[:300]}") from e
        except Exception as e:
            last_err = e
            time.sleep(min(20, 2 ** attempt))
    raise last_err or RuntimeError("HTTP request failed")


def gate_images_decision1(
    title: str,
    images: list[tuple[str, Path]],
    api_key: str,
    threshold: float = 0.55,
) -> tuple[list[tuple[str, Path, float]], int]:
    """Use gemini-decision-1 to filter high-value informational images in batched calls."""
    kept: list[tuple[str, Path, float]] = []
    total_in_tokens = 0
    batch_size = 10

    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        inputs: list[dict[str, Any]] = [{"type": "text", "text": f"Note title: {title}"}]
        questions: dict[str, Any] = {}
        valid_items: list[tuple[str, str, Path]] = []

        for idx, (ref, path) in enumerate(batch, 1):
            b64 = render_jpeg_b64(path, max_side=512, quality=75)
            if not b64:
                continue
            qkey = f"img_{idx}"
            inputs.append({"type": "text", "text": f"Image {idx} ({path.name}):"})
            inputs.append({"type": "image", "data": b64, "mime_type": "image/jpeg"})
            questions[qkey] = {
                "type": "noul",
                "instructions": (
                    f"Does Image {idx} contain substantive informational content worth indexing in a personal "
                    "AI/tech/finance/research knowledge base (such as readable text screenshots, diagrams, "
                    "architecture charts, code, math formulas, tables, data charts, tutorial slides, or "
                    "informative product UI), rather than merely decorative photos, memes, selfies, portraits, "
                    "avatars, or generic scenery?"
                ),
            }
            valid_items.append((qkey, ref, path))

        if not questions:
            continue

        res = http_post_json(
            "https://generativelanguage.googleapis.com/v1beta/decisions",
            {"model": DECISION_MODEL, "input": inputs, "questions": questions},
            {"Content-Type": "application/json", "x-goog-api-key": api_key},
            timeout=45,
        )
        usage = res.get("usage", {})
        total_in_tokens += int(usage.get("total_input_tokens", 0))
        answers = res.get("answers", {})
        for qkey, ref, path in valid_items:
            prob = float(answers.get(qkey, {}).get("noul", 0.0))
            if prob >= threshold:
                kept.append((ref, path, prob))

    return kept, total_in_tokens


def extract_visual_notes_flash(
    title: str,
    kept_images: list[tuple[str, Path, float]],
    api_key: str,
    model: str = VISION_MODEL,
) -> tuple[list[str], int, int]:
    """Use Gemini Flash Lite to extract concise, searchable text & diagram要点 from kept images."""
    all_lines: list[str] = []
    in_tokens = 0
    out_tokens = 0
    batch_size = 6

    for start in range(0, len(kept_images), batch_size):
        batch = kept_images[start : start + batch_size]
        parts: list[dict[str, Any]] = [
            {
                "text": (
                    f"笔记标题：{title}\n"
                    "你是个人知识库（Loom）的视觉信息提取器。请逐张提取下面图片中的核心干货信息（OCR关键文字、架构/流程逻辑、代码片段、公式、数据指标、对比结论），"
                    "用于后续全文搜索与 AI 检索。\n"
                    "要求：\n"
                    "1. 严格按以下 Markdown 列表格式输出，每张图 1 条（不输出开场白或总结）：\n"
                    "   - **图 {序号}（`{文件名}`）**：{精炼要点，40~160字；保留英文专有名词、模型名、代码标识符、关键数字}\n"
                    "2. 如果某张图实测几乎没有可读干货信息，直接跳过不输出。"
                )
            }
        ]
        valid_cnt = 0
        for offset, (_, path, _) in enumerate(batch, 1):
            img_no = start + offset
            b64 = render_jpeg_b64(path, max_side=1280, quality=82)
            if not b64:
                continue
            parts.append({"text": f"图 {img_no}（文件名：`{path.name}`）："})
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
            valid_cnt += 1

        if valid_cnt == 0:
            continue

        res = http_post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
            {
                "contents": [{"parts": parts}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1400},
            },
            {"Content-Type": "application/json"},
            timeout=90,
        )
        usage = res.get("usageMetadata", {})
        in_tokens += int(usage.get("promptTokenCount", 0))
        out_tokens += int(usage.get("candidatesTokenCount", 0))

        cands = res.get("candidates") or []
        if cands:
            txt = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", [])).strip()
            for ln in txt.splitlines():
                s = ln.strip()
                if s and not s.startswith("```"):
                    all_lines.append(s)

    return all_lines, in_tokens, out_tokens


def update_markdown_with_enrichment(md_path: Path, visual_lines: list[str], kept_count: int) -> None:
    """Safely mark `loom_img_enriched: true` in frontmatter and append collapsed Callout."""
    raw = md_path.read_text(encoding="utf-8", errors="ignore")

    # 1. Mark frontmatter surgically without reformatting existing YAML
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            fm = raw[:end_idx]
            if "loom_img_enriched:" not in fm:
                raw = fm + "\nloom_img_enriched: true" + raw[end_idx:]
    else:
        raw = "---\nloom_img_enriched: true\n---\n\n" + raw

    # 2. Append collapsed Obsidian Callout if visual notes were extracted
    if visual_lines and "> [!abstract]- Loom 视觉解析" not in raw:
        callout_lines = [f"> [!abstract]- Loom 视觉解析（共 {kept_count} 张干货图）"]
        for ln in visual_lines:
            callout_lines.append(f"> {ln}")
        raw = raw.rstrip() + "\n\n" + "\n".join(callout_lines) + "\n"

    md_path.write_text(raw, encoding="utf-8")


def extract_note_images(md_path: Path, vault: Path, img_idx: dict[str, Path]) -> tuple[str, bool, list[tuple[str, Path]]]:
    raw = md_path.read_text(encoding="utf-8", errors="ignore")
    title = md_path.stem
    already = False
    body = raw

    if raw.startswith("---\n"):
        end_idx = raw.find("\n---", 4)
        if end_idx != -1:
            fm = raw[4:end_idx]
            body = raw[end_idx + 4 :]
            if re.search(r"^\s*loom_img_enriched:\s*true\s*$", fm, re.M):
                already = True
            tm = re.search(r'^\s*title:\s*["\']?(.+?)["\']?\s*$', fm, re.M)
            if tm:
                title = tm.group(1).strip()

    if "> [!abstract]- Loom 视觉解析" in body:
        already = True

    if already:
        return title, True, []

    wikilinks = re.findall(r"!\[\[([^\]|#]+)", body)
    mdlinks = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)
    seen: set[Path] = set()
    resolved: list[tuple[str, Path]] = []
    for ref in wikilinks + mdlinks:
        p = resolve_image_path(ref, md_path, vault, img_idx)
        if p is not None and p not in seen:
            seen.add(p)
            resolved.append((ref.strip(), p))

    return title, False, resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Loom multimodal image gating + enrichment pipeline")
    parser.add_argument("--limit", type=int, default=0, help="Max number of notes to process (0 = all)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent worker threads (default: 6)")
    parser.add_argument("--threshold", type=float, default=0.55, help="Decision 1 noul threshold (default: 0.55)")
    parser.add_argument("--dry-run", action="store_true", help="Scan & count only without API calls or writes")
    parser.add_argument("--no-sync", action="store_true", help="Skip loom-rag incremental sync after enrichment")
    args = parser.parse_args()

    cfg = load_config()
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key and not args.dry_run:
        raise SystemExit("Missing gemini_api_key in ~/.config/loom/config.json")

    t0 = time.time()
    print("=== Loom Multimodal Image Enrichment (Decision 1 Gate + Flash Lite Extract) ===")
    img_idx = build_image_index(VAULT_ROOT)

    candidates: list[tuple[Path, str, list[tuple[str, Path]]]] = []
    skipped_already = 0
    for md in sorted(CLIPPINGS_ROOT.rglob("*.md")):
        title, already, imgs = extract_note_images(md, VAULT_ROOT, img_idx)
        if already:
            skipped_already += 1
            continue
        if imgs:
            candidates.append((md, title, imgs))

    if args.limit > 0:
        candidates = candidates[: args.limit]

    total_imgs_to_gate = sum(len(x[2]) for x in candidates)
    print(f"  Candidates: {len(candidates)} notes ({total_imgs_to_gate} images) | Already enriched: {skipped_already}")
    if args.dry_run or not candidates:
        return

    lock = threading.Lock()
    stats = {
        "notes_processed": 0,
        "notes_enriched": 0,
        "notes_filtered_out": 0,
        "notes_failed": 0,
        "imgs_gated": 0,
        "imgs_kept": 0,
        "decision_in_tokens": 0,
        "vision_in_tokens": 0,
        "vision_out_tokens": 0,
    }

    def process_one(item: tuple[Path, str, list[tuple[str, Path]]]) -> None:
        md, title, imgs = item
        try:
            kept, d_tok = gate_images_decision1(title, imgs, api_key, threshold=args.threshold)
            v_lines: list[str] = []
            v_in = 0
            v_out = 0
            if kept:
                v_lines, v_in, v_out = extract_visual_notes_flash(title, kept, api_key)
            update_markdown_with_enrichment(md, v_lines, len(kept))
            with lock:
                stats["notes_processed"] += 1
                stats["imgs_gated"] += len(imgs)
                stats["imgs_kept"] += len(kept)
                stats["decision_in_tokens"] += d_tok
                stats["vision_in_tokens"] += v_in
                stats["vision_out_tokens"] += v_out
                if v_lines:
                    stats["notes_enriched"] += 1
                else:
                    stats["notes_filtered_out"] += 1
                done = stats["notes_processed"]
                if done % 50 == 0 or done == len(candidates):
                    d_usd = (stats["decision_in_tokens"] / 1e6) * PRICE_DECISION_IN
                    v_usd = (stats["vision_in_tokens"] / 1e6) * PRICE_FLASH_LITE_IN + (
                        stats["vision_out_tokens"] / 1e6
                    ) * PRICE_FLASH_LITE_OUT
                    print(
                        f"  [PROGRESS] {done}/{len(candidates)} notes | "
                        f"kept {stats['imgs_kept']}/{stats['imgs_gated']} imgs | "
                        f"spend ~${d_usd + v_usd:.4f} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )
        except Exception as e:
            with lock:
                stats["notes_failed"] += 1
            print(f"  [WARN] Failed {md.name}: {e}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(process_one, c) for c in candidates]
        for fut in as_completed(futs):
            fut.result()

    d_usd = (stats["decision_in_tokens"] / 1e6) * PRICE_DECISION_IN
    v_usd = (stats["vision_in_tokens"] / 1e6) * PRICE_FLASH_LITE_IN + (
        stats["vision_out_tokens"] / 1e6
    ) * PRICE_FLASH_LITE_OUT

    rag_res = None
    embed_usd = 0.0
    if not args.no_sync and stats["notes_enriched"] > 0:
        print("=== Running Incremental Loom RAG Sync ===")
        sys.path.insert(0, str(RAG_DIR))
        from rag_engine import ObsidianRAG

        rag = ObsidianRAG()
        rag_res = rag.sync(force=False)
        # Estimate embedding cost: ~500 tokens/chunk * $0.20/1M
        embed_usd = (rag_res.get("new_chunks_embedded", 0) * 500 / 1e6) * 0.20
        print(
            f"  [RAG] docs={rag_res['total_docs']} | chunks={rag_res['total_chunks']} | "
            f"updated={rag_res['updated']} | new_chunks={rag_res['new_chunks_embedded']} ({rag_res['elapsed_sec']}s)"
        )

    total_usd = d_usd + v_usd + embed_usd
    bill = {
        **stats,
        "elapsed_sec": round(time.time() - t0, 1),
        "cost_usd": {
            "decision_1": round(d_usd, 4),
            "flash_lite_vision": round(v_usd, 4),
            "embedding_2_est": round(embed_usd, 4),
            "total_usd": round(total_usd, 4),
            "total_cny": round(total_usd * USD_TO_CNY, 2),
        },
        "rag": rag_res,
    }
    print("\nBILL_JSON:" + json.dumps(bill, ensure_ascii=False))


if __name__ == "__main__":
    main()
