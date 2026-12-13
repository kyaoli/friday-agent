# Friday Agent

[English](README.md) · 简体中文

Friday 是一个在 Linux 终端里工作的个人 AI 助手。你可以让它读代码、运行命令、修改文件，也可以随时退出，回来后接着上次的任务继续。会话和工具记录保存在本机，推理使用你指定的 OpenAI 兼容接口。

## 从只读浏览开始

需要 Python 3.11+、uv，以及支持 Landlock ABI 3 或更高版本的 Linux 内核。

```bash
uv sync --locked
cp .env.example .env
```

在 `.env` 中填入 `FRIDAY_API_KEY`。如果使用其他服务商，同时修改 `FRIDAY_BASE_URL` 和 `FRIDAY_MODEL`，选择支持工具调用的 Chat Completions 模型。

```bash
uv run friday --workspace . --mode read-only
```

试着问：「从终端输入一条消息到模型返回结果，经过了哪些函数？请标出文件路径。」输入 `/` 可以筛选命令，输入 `/trace` 查看它实际读了哪些文件。

## 在终端里工作

| 想做什么 | 命令 |
| --- | --- |
| 列出会话，重新打开一段对话 | `/sessions`、`/switch ID` |
| 继续意外中断的任务 | `/resume ID` |
| 查看工具调用和用量 | `/trace`、`/stats` |
| 压缩长对话，或提取可跨会话使用的记忆 | `/compact`、`/observe` |
| 切换配色 | `/theme light`、`/theme dark`、`/theme auto` |

需要编辑文件时，用 `/mode workspace-write` 允许写入工作区。启动时不指定工作区，Friday 会为会话创建独立目录。默认的 `--approval ask` 会在需要确认时询问；无人值守时，`--approval never` 会拒绝这些操作。

## 中断后发生了什么？

Friday 在执行工具前，先把模型回复和所有工具调用一起写入 SQLite。如果进程在命令完成后、结果落盘前退出，恢复时会把该调用标为结果未知，让助手先检查现场，避免直接重复执行。

用 `uv run friday list` 找到会话 ID，再运行 `uv run friday replay ID --check`，即可离线重建并核对模型请求。回放不需要 API 密钥，也不会再次执行命令。

## 记忆与扩展

- **长对话**：过长的工具输出单独保存，模型需要时再分段读取。压缩后仍可搜索原始会话，核对当时的决定。
- **跨会话记忆**：设置 `FRIDAY_OBSERVER=1` 可自动提取偏好和待办。默认数据目录是 `.friday/`，可用 `FRIDAY_DATA_DIR` 指定固定位置。
- **工具与协作**：通过 `FRIDAY_MCP_CONFIG` 接入 MCP 服务，或在工作区的 `.friday/skills/` 下添加包含 `SKILL.md` 的技能目录。多个只读子助手可以并行查阅同一工作区。
- **定时任务**：用 `uv run friday cron add --help` 查看延时任务和 UTC 定时规则，用 `uv run friday cron serve` 运行调度器。
