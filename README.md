# Obsidian Typewriter Custom Snippets & X Likes Sync

基于 Obsidian **Typewriter** 主题的 CSS 定制片段 + X (Twitter) 点赞增量同步到 Obsidian 的脚本工具集。

## CSS 片段（放入 `.obsidian/snippets/`）

- `folder-colors.css`：左侧边栏文件夹整块分组配色（适配浅色/深色模式、紧凑子项缩进、修复选中态边界）。
- `default-font.css`：还原 Obsidian 默认系统字体（覆盖 Typewriter 自带的 iA Writer / JetBrains Mono）。
- `table.css`：修复桌面端表格被主题强行撑满 100% 宽度及未超宽出现多余横向滚动条的问题。
- `mobile-table.css`：将表格横向滚动和 `min-width: 100%` 限制在移动端（`body.is-mobile`），并保留单元格多行换行与缩进。
- `imagewidth.css`：图片等比限高并排显示，多图自动横向排列与换行。
- `x-clipping-props.css`：为带 `cssclasses: [x-clipping]` 的 X 收藏笔记默认收起顶部属性栏（悬停或聚焦时展开）。

## X (Twitter) 迁移与增量同步脚本（`scripts/`）

- `scripts/x_likes_fetch.py`：后台增量拉取 X Likes（无需打开 Chrome，动态获取最新 GraphQL `queryId`，带温和限速与永久去重）。
- `scripts/x_likes_apply.py`：下载图片、自动补抓 X-Article 长文与封面图双链、内嵌视频直链、按 Obsidian Bases 模板写入 `Clippings/X/` 并更新永久去重库。
- `scripts/echo_x_to_obsidian.py` & `scripts/migrate_all_echo_x.py`：将 Echo 本地 X 存量归档一次性迁移至 Obsidian。

> 注：X 登录 Cookie 与永久去重记录存放在本机私有目录 `~/.config/x-to-obsidian/`，不包含在本仓库中。

## Loom RAG 精选知识底座（`loom-rag/`）

- **默认准入规则**：
  - `iCloud Drive/Loom/raw/` 下的解析资料（PDF、课程字幕等，除 `CATALOG.md` 与 `youtube_raw/`）**默认全部纳入索引**。
  - Obsidian `Clippings/`（含 X Likes、小红书、网页摘录等外围阅读室笔记）**默认跳过，不进入索引**；历史已索引的未打标 `Clippings/` 会在下次 `sync` 时自动清理移出 `index.db`。
- **手动晋升精华笔记到 Loom RAG**：
  在 Obsidian `Clippings/` 笔记的 YAML frontmatter 中添加以下任一标记即可纳入索引（严格只读，不修改笔记正文）：
  - `loom_rag: true`（推荐；设为 `loom_rag: false` 可显式排除，优先级高于 `tags`）
  - 或在 `tags` 中加入 `loom`、`loom-rag` 或嵌套标签 `loom/*`（如 `loom/rag`）
- **单元测试**：
  ```bash
  /Users/shen/Projects/loom/loom-rag/.venv/bin/python -m unittest discover -s loom-rag/tests -v
  ```
