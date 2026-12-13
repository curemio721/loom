# Loom — Agent 待办（TODO_AGENT）

> 更新日期：2026-12-13 · 约定：`[ ]` 待办 / `[▶]` 进行中 / `[x]` 已完成  
> 供跨对话与多 Agent 共享读取与更新。

## 进行中 / 待办

- [ ] 持续运行每日 22:00 `Daily X Likes Sync (Obsidian)` 定时任务（仅在 Cookie 过期或出现 ≥ 9 分高优内容时提醒）
- [ ] 后续随论文库增长，按需完善 `Loom/raw/` 精读论文元数据规范与活教材回填联动

## 已完成

- [x] 完成 6 本大部头经典教材自动分类、解析（4,451 页）与增量向量入库（`index.db` 现共 27 篇精选文档 / 18,397 切片）
- [x] 同步更新 Obsidian `Clippings/收藏库.base` 与 `Clippings/收藏侧栏导航.base` 筛选条件至 `read` / `star`，并新增「已星标 / 进 RAG」视图
- [x] 使用 `gemini-decision-1` 补齐 `Clippings/X/` 全部 48 篇整数评分笔记的两位小数评分（全库 2,134 篇 100% 统一为两位小数 `1.27~8.98`）
- [x] 重构 `Loom/raw/` 分类目录与统一命名规范（拆分 `stanford-cs336/`、`stanford-cme295/`、`llm-foundations/`、`papers/`、`talks/`、`deep-learning/`），迁移存量文件并实现 `loom_urls.txt` 入库后自动移除已入库链接
- [x] Loom RAG 与 Obsidian `Clippings/` 解耦，重建纯净 `index.db`（仅保留 `Loom/raw/` 与手动晋升笔记）
- [x] 新增 `loom_decision_tagger.py --x-classify-only`（仅调用 Decision 1 分类打分，零 Flash API）
- [x] 更新 `x_likes_apply.py`：改为 `star: false` + `read: false`（Obsidian Checkbox），移除 `status`、`summary` 与正文顶部 `AI 摘要`
- [x] 对齐 `loom-rag/rag_engine.py` 以 `star: true` 作为 `Clippings/` 晋升准入开关
- [x] 批量无损迁移 Obsidian `Clippings/` 下 2,089 篇旧笔记（X 1,519 / 小红书 563 / Others 7）
- [x] 更新每日 22:00 定时任务为 Decision 1 分类 + Agent 自身生成标题与翻译
