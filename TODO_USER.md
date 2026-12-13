# Loom — 你的待办（TODO_USER）

> 更新日期：2026-12-13 · 约定：`[ ]` 待办 / `[▶]` 进行中 / `[x]` 已完成

## 待处理

- [ ] 决定是否同步更新 Obsidian 里的 `Clippings/收藏库.base` 和 `Clippings/收藏侧栏导航.base`，把旧筛选字段（`status` / `summary`）改为新的 `read` / `star`
- [ ] 在日常使用中筛选真正想进 Loom RAG 的精华笔记，在 Obsidian 里勾选 `star: true`
- [ ] 挑 1~2 份当前主线最硬核的精读论文或教材，放入 `iCloud Drive/Loom/raw/` 对应主题目录

## 已完成

- [x] 敲定架构分工：Obsidian 定位为外围阅读室（默认不进 RAG），Loom RAG 定位为高纯度体系化底座（仅收录 `Loom/raw/` 精选文献与勾选 `star: true` 的笔记）
- [x] 敲定 X Likes 同步策略：每日 22:00 定时抓取到 Obsidian，仅用 `gemini-decision-1` 分类打分，标题与非中文翻译由 Antigravity Agent 走 Ultra 订阅额度完成，移除 `summary`
