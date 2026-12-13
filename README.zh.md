# Friday Agent

[English](README.md) · 简体中文

Friday 是一个 Linux 终端助手，能读代码、跑测试、修改文件。任务中断后，你可以检查哪些命令已经运行，接着完成任务，或离线核对当时发给模型的请求。会话和工具记录保存在本机，模型请求发往你指定的 OpenAI 兼容接口。

![Friday 在 Bubblewrap 只读沙箱中读取两个文件并运行测试](assets/terminal.png)

*截图来自实际运行的 TUI。模型回复由离线脚本提供，文件读取和命令执行使用真实的本地工具。*

<details>
<summary>继续看同一段会话：外部读取审批、搜索和离线回放</summary>

读取项目外的参考文件前，Friday 会显示路径并征求同意。

![核对工作区外的路径，决定是否授予读取权限](assets/approval.png)

输入 `/resume temp`，按标题找回这段会话。

![补全菜单中的匹配会话](assets/search.png)

`/replay` 离线核对了 6 次模型请求和 4 个工具结果。

![离线回放结果 verified 为 True](assets/replay.png)

</details>

## 快速开始

在仓库根目录运行以下命令。需要 Python 3.11+、uv，以及支持 Landlock ABI 3 或更高版本的 Linux 内核。没有 API 密钥也可以直接运行[离线测试](#离线测试)。

**从旧版迁移？请先退出 Friday。** 如果 `~/.friday` 尚不存在，将原私有数据目录移到这里，把 Friday 配置移到 `~/.friday/.env`，并设置 `FRIDAY_DATA_DIR=~/.friday`。若新旧目录都已存在，先分别备份，再决定使用哪一份。

```bash
uv sync --locked
mkdir -p -m 700 ~/.friday
cp -n .env.example ~/.friday/.env
chmod 600 ~/.friday/.env
```

在 `~/.friday/.env` 中填入 `FRIDAY_API_KEY`。切换服务商时，修改 `FRIDAY_BASE_URL` 和 `FRIDAY_MODEL`，选择支持工具调用的 Chat Completions 模型。仅当用户目录的配置不存在时，Friday 才读取启动目录的 `.env`。同名环境变量优先。

```bash
uv run friday --workspace . --mode read-only
```

试着问：**「从终端输入一条消息到发出模型请求，经过了哪些函数？请标出文件路径。」** 按 **Ctrl+O** 展开工具参数和输出，核对实际读取的文件。输入 `/trace` 查看步骤和工具状态，输入 `/` 浏览命令。

## 一轮对话怎样执行

![执行引擎根据历史事件构建上下文，请求模型并检查工具权限。工具结果写入 SQLite，供下一步使用。](assets/architecture.svg)

- **执行与恢复**：[执行引擎](src/friday_agent/engine.py)先将模型回复和全部工具调用一起写入 [SQLite 事件日志](src/friday_agent/store.py)，再派发工具。如果命令已执行、结果还没保存，进程就退出了，恢复时会把结果标为 `unknown`。再次执行前应先检查现场。
- **离线回放**：[回放器](src/friday_agent/replay.py)从历史事件重建每一步模型请求，逐一与原请求比对。无需密钥，不会重新运行工具。它核对的是历史记录，不能证明当前文件仍与当时相同。
- **上下文与记忆**：[上下文压缩](src/friday_agent/context.py)缩短模型看到的历史，原始会话仍可搜索。开启 `FRIDAY_OBSERVER=1` 后，Observer 会提取偏好和待办，Reflector 会整理已有观察记录。这些额外模型调用默认关闭。
- **工具与委派**：[子代理](src/friday_agent/delegation/)可以和主代理同时写代码、跑命令、使用技能和 MCP。每个代理独立记录会话，沿用父任务的[权限与审批策略](src/friday_agent/policy.py)。

退出后也可以检查会话。用 `list` 输出的会话 ID 替换下方的 `ID`：

```bash
uv run friday list
uv run friday trace ID
uv run friday replay ID --check
```

## 让多个代理一起工作

例如：“派两个子代理，一个写 JSON 导出函数，一个写测试。你负责接入命令行，最后跑测试并检查导出文件。”

在终端用 `/agents` 查看分工和状态，`/agent tests` 查看名为 tests 的子代理记录，按 Esc 返回。`/stop tests` 中断这条分支，不会撤销已经完成的写入。要追加任务，告诉主代理继续交给 tests。工作区是共享的：修改已有文件前先读，遇到 `WRITE_CONFLICT` 重新读取并合并。Shell 和外部编辑器不受文件工具锁约束，重叠修改应交给同一个代理。

`spawn_subagent` 立即返回。默认 `fresh` 从独立任务开始；`fork` 还带上已完成的对话，不含正在委派的这一轮。`send_message` 在接收方下一次请求前投递，空闲代理会开启新一轮。`wait_agent` 等待消息或任务结束，不占执行名额。完成通知自动发回父代理。重启后，继续父会话可接收未读结果；对结果未知的操作先检查工作区。子会话可单独回放，不作为长期记忆来源。

默认并发 3（`FRIDAY_SUBAGENT_CONCURRENCY`），深度 1（`FRIDAY_SUBAGENT_DEPTH`，1–8）。每轮所有子代理合计最多 120 步（`FRIDAY_SUBAGENT_STEPS`，也限制启动次数）。单次子任务最多 30 个工具步骤和一次最终回答，限时 15 分钟，且不能超过主任务剩余时间（整轮 20 分钟）。

## 会话与工作区

| 想做什么 | 命令 |
| --- | --- |
| 查看工作区、配置来源和权限 | `/workspace` |
| 留在当前目录，新建对话 | `/new` |
| 查找并打开历史，不启动任务 | `/sessions`、`/resume 标题或ID`、`/switch 标题或ID` |
| 继续当前会话中断的任务 | `/continue` |
| 查看执行状态、用量或回放 | `/trace`、`/stats`、`/replay` |
| 压缩对话或提取记忆 | `/compact`、`/observe` |
| 切换配色 | `/theme light`、`/theme dark`、`/theme auto` |

Friday 启动时选定工作区，优先级依次为 `--workspace`、环境变量 `FRIDAY_WORKSPACE`、配置文件中的同名设置、默认值 `~/workspace/friday`。相对路径从启动目录解析，缺少的目录会自动创建。工作区应与私有数据目录（`FRIDAY_DATA_DIR`，默认 `~/.friday`）分开。

要处理其他项目，另用 `uv run friday --workspace /path/to/project` 启动。打开历史不会切换目录；如果上次使用的工作区不同或未知，Friday 会提示你，跨目录继续中断的任务还需确认。切换目录后的第一轮会记录新的 `AGENTS.md` 规则，旧请求仍可回放。不同会话共享文件和技能，外部读取授权按会话隔离。旧版 `~/.friday/workspaces/<会话 ID>/` 下的文件可按需复制到新工作区。

<details>
<summary>会话标题、滚动与复制</summary>

输入 `/resume 滚轮` 可按标题搜索，只有一个匹配时按 Enter 即可打开。多个会话同名时，用 ↑/↓ 选择，旁边的短 ID 可用于区分。也可以直接输入完整 ID。

首轮成功回复后，Friday 会用当前模型发起一次短请求，概括首轮问答并保存标题。TUI 在后台完成命名。已有会话、命名失败或设置 `FRIDAY_AUTO_TITLE=0` 时，Friday 从首条提问提取本地标题。

鼠标停在对话区或输入框上都可以用滚轮翻看对话。按 PgDn 回到最新消息，↑/↓ 仍可切换历史输入。在对话区直接拖选文字，松开鼠标即可通过 OSC 52 复制到本机剪贴板。若终端不允许写入剪贴板，按 F4 切换到原生选择模式，拖选并用终端快捷键复制，再按 F4 恢复滚动。

</details>

## 权限模式

用 `read-only` 浏览项目，准备编辑时按 `Shift+Tab` 或输入 `/mode workspace-write`。受限模式下，默认的 `--approval ask` 会在需要确认时询问；`--approval never` 会拒绝需要确认的操作。

### 完全访问模式

只在信任当前任务、代码和已配置的 MCP 服务时使用。用 `Shift+Tab` 或 `/mode full-access` 切换时确认一次，默认拒绝。显式运行 `uv run friday --mode full-access` 就代表同意，不再弹窗。

底栏显示 `sandbox none` 和 `approval off` 时，Shell 不受 Friday 的沙箱限制，文件工具可直接读写工作区外的路径，已启用的 MCP 工具也不再逐次审批。这包括读取敏感文件、删除文件和修改远端资源。此时 `--approval never` 不会阻止这些调用。权限仍受操作系统账号限制。Shell 保留进程监督、取消和超时机制（默认 120 秒，最长 300 秒）。

模式在当前进程中跨普通会话生效，`/new` 不会重置它。用 `/mode workspace-write` 或 `/mode read-only` 恢复沙箱和原审批策略。子代理也会继承当前模式，跨工作区继续旧任务仍需确认。

### 沙箱与依赖安装

在默认的 `workspace-write` 模式下，让 Friday 在项目里运行 `uv sync --locked`（已有锁文件时）。若 uv 安装在用户目录，先核对并批准它的可执行文件。TUI 底栏显示当前后端，`/stats` 显示自动降级的原因。

- `FRIDAY_SANDBOX=auto`（默认）：在临时目录实际启动 Bubblewrap 并测试写入和 chmod。失败才探测 Landlock；两者都不可用时拒绝启动受限任务。用户命令失败后不会自动换后端重跑。
- `uv run friday --sandbox bubblewrap`：只用 Bubblewrap。需支持用户命名空间、文件描述符挂载和 `--disable-userns` 的 `/usr/bin/bwrap`，以及 `/usr/bin/python3`。在独立挂载空间内再应用 Landlock 和 Seccomp。可写工作区支持 chmod 和时间戳更新，uv 缓存放在工作区的 `.friday/uv-cache`，不自动下载 Python。前台 Shell 默认 120 秒，最长 300 秒。
- `--sandbox landlock`：保留原有的严格过滤，工作区内也禁止 chmod 和时间戳更新。单纯批准执行 uv 不能解除限制。此后端和只读模式的 Shell 默认 10 秒，最长 30 秒。

命令行选项优先于配置。`--sandbox none` 不会解除受限模式的隔离。受限模式不隔离网络；不要把秘密、宿主服务套接字或指向敏感文件的硬链接放在可写目录里。

<details>
<summary>工作区外的文件、Git worktree 与单次写入授权</summary>

例如，仓库中的 `docs` 链接到外部文档目录。Friday 列出它之前会显示真实路径。按 `y` 授予当前会话只读权限，按 `n` 拒绝。目录授权覆盖子目录；只读某个文件时可以单独授权该文件。切换到其他会话不会继承权限，退出 Friday 后授权失效。Friday 的私有数据不能通过此流程开放。

例如，`cd project && ls docs/` 会从 `project` 解析软链接；`cd project && git log` 和 `git -C project log` 都会检查该项目的 worktree 元数据。沙箱无法读取元数据时，Git 也可能报 “not a git repository”，不能据此判定仓库已损坏。

在受限模式下，Friday 会根据 Shell 命令提示审核 Git worktree 元数据、虚拟环境解释器和外部开发工具。请核对弹窗中的只读路径和可执行文件。脚本动态拼出的路径可能无法预判，Agent 可以通过 `run_shell` 的 `read_paths` 声明所需路径。读取授权不会放开外部写入，也不会自动重跑失败的命令。

如果缓存必须放在工作区外，`run_shell` 可通过 `write_paths` 和 `justification` 申请已有目录，路径不能含软链接，目录之间不能重叠。请核对真实路径和完整命令。仅在 `workspace-write` 模式下，批准后这条命令及其子进程能读取、改写和删除目录内的文件；下一条命令需重新申请。只读或无人值守时不会放行。

</details>

## 技能、MCP 与定时任务

把技能放在工作区的 `.friday/skills/<名称>/SKILL.md` 或 `.friday/skills/@<作者>/<名称>/SKILL.md`，在 YAML 头部填写 `name` 和 `description`。Friday 下一轮会重新扫描。将 `FRIDAY_MCP_CONFIG` 指向可信的 MCP 服务配置文件即可接入工具。

创建和执行任务时选择同一个工作区。下面的例子安排一次 60 秒后到期的只读检查。用会话 ID 替换 `ID`，保持调度器运行以处理到期任务。

```bash
uv run friday --workspace . --mode read-only cron add ID "总结最近的改动" --delay 60
uv run friday --workspace . --mode read-only cron serve
```

`cron add --help` 也提供 UTC 定时规则。任务绑定工作区路径和目录身份，其他项目的任务留给对应调度器处理。创建和执行时只要一方是只读，任务就只读；最高权限为工作区可写，无人值守时不能批准额外操作。旧任务没有绑定工作区，或原目录已被替换时，用 `cron list` 核对记录，再用 `cron delete 任务ID` 删除并在正确目录重新创建。

## 离线测试

```bash
uv sync --locked
FRIDAY_DATA_DIR=$(mktemp -d) uv run --locked pytest -q -rs
```

测试使用脚本模拟模型响应，实际启动本地进程，数据相互隔离。装好依赖后无需模型密钥。挂载隔离测试需要可用的 Bubblewrap；一项 LongMemEval 校验需要本地数据集。`-rs` 会列出跳过原因。

只验证崩溃恢复时，运行 `uv run --locked pytest -v tests/test_crash_recovery.py`。测试在临时目录启动独立进程，用 SIGKILL 中断执行，再从原数据库恢复并离线回放。`insert:` 表示事件已写入但事务尚未提交，`commit:` 表示整批已提交。工具测试用追加写入暴露重复操作：若命令已生效但结果尚未提交，恢复时应标为“结果未知”，由脚本模型先查文件再补做缺失操作。

### 评测复现

首次准备 LoCoMo 和 LongMemEval-S 公开输入时，联网运行第一条命令。它会下载缺失的文件，并核验 `.friday/eval_cache/` 中的数据版本。第二条命令可**离线**预览样本选择与分批计划，不调用模型，也不产生分数。

```bash
uv run --locked python -c 'from eval import locomo_data, longmemeval_data; locomo_data.read_dataset(download=True); longmemeval_data.read_dataset(download=True)'
uv run --locked python -m eval.run_memory_eval --plan
```

[在线运行时评测](eval/run_e2e_eval.py)和[记忆评测](eval/run_memory_eval.py)会产生付费请求，共享调用预算，固定使用 `deepseek-flash`。请配置对应的 `FRIDAY_API_KEY`、`FRIDAY_BASE_URL` 和 `FRIDAY_MODEL`，也可沿用旧的 `DEEPSEEK_API_KEY` 和 `DEEPSEEK_BASE_URL`。CLI 评测关闭自动标题。运行前先查阅 `--help`，并指定新的私有输出路径。

完整运行 7 个场景时，评测器按共享账本的剩余额度为后续场景预留调用，前面未用完的额度可供后续使用。账本上限为 65 次。报告中的 `call_plan` 是预留计划，`usage.calls` 是实际调用数。任务通过数和会话回放通过数分别统计。

对已结束的会话运行 `uv run --locked python -m eval.e2e.trajectory /path/to/sessions.sqlite3`，可离线核验回放并查看工具统计，输出不含消息正文。`immediate` 包括同批已排队的调用；`next_decision` 跳过这些调用，按上次工具状态统计下一步动作。每条未成功的结果计一次，同批多个结果可能共用一次后续决策。重复调用也可能是修改后的必要复查。

### 编程任务配对评测

使用 [Exercism Python](https://github.com/exercism/python/tree/1cc1ba5719672d8cf2342c7b3e3cb5030f40d863/exercises/practice) 的 40 道公开练习，对比 Friday 与官方 nanobot-ai 0.4.2 的 AgentLoop。两组都能看到测试。独立沙箱恢复原版测试并检查提交的实现；端到端通过还要求模型正常给出最终答复。

需要 Linux、Bubblewrap 和 /usr/bin/python3（3.12）。将 RUN 设为仓库外尚不存在的私有目录。配对实验与原七项验收分开计费，每题每组限时 300 秒、最多调用模型 10 次，合计上限 800 次。最后一条命令仅对已有结果离线复验。

```bash
sdk="$PWD/.friday/eval_cache/nanobot-sdk"
uv pip install --python /usr/bin/python3 --target "$sdk" nanobot-ai==0.4.2
PYTHONPATH="$sdk" TIKTOKEN_CACHE_DIR="$sdk/tiktoken_cache" /usr/bin/python3 -P -S -B -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
FRIDAY_DATA_DIR=$(mktemp -d) uv run --locked pytest -q
uv run --locked python -m eval.run_e2e_eval --paired "${RUN:?}"
uv run --locked python -m eval.e2e.verify_pairs "${RUN:?}"
```

### 工程任务配对评测

沿用上面的 SDK 环境，另设一个**全新的私有目录**。20 题中有 8 道上游项目历史缺陷修复；其余为自拟场景：4 道基于 CPython 文档与源码的迁移核验、4 道基于 FiveThirtyEight 数据的并行分析、4 道本地提交落盘后强制中断的恢复任务。分别记录产物正确性和端到端通过情况；后者还要求正常答复，协作题须有子任务执行时间重叠的证据，恢复题须实际中断并重启。

第一条命令验证隐藏用例在上游修复前失败、修复后通过。首次准备素材需要网络。第二条命令**产生费用**：单轮每题每组最多 300 秒、20 次请求，子代理和重启共用额度，全轮最多 800 次。最后一条命令只做离线复核。

```bash
uv run --locked python -m eval.e2e.issues
uv run --locked python -m eval.run_e2e_eval --engineering "${ENGINEERING_RUN:?}"
uv run --locked python -m eval.e2e.verify_pairs "${ENGINEERING_RUN:?}"
```

## 使用限制与中断处理

Shell 使用 Bash 的 `pipefail`，管道前段失败会反映到工具状态。大输出以预览和 `read_spill` 句柄返回；超过 8 MiB 会停止命令并仅保留前 8 MiB。只读模式不允许创建临时文件，可用 `.venv/bin/python -B -m pytest -s -p no:cacheprovider --collect-only` 收集测试。需要创建缓存的 `uv run` 请使用 `workspace-write`。

看大文件时，可以让 Friday 只读相关行。`read_file` 的 `start_line` 和 `end_line` 从第 1 行算起，包含首尾两行。按行读取支持最大 8 MiB 的文件，单次最多返回 64 KiB。工具输出超过 `FRIDAY_SPILL_CHARS`（默认 16,384 个字符）时会转存到当前会话。`read_spill` 默认读取 4,096 个字符，单次最多 8,192 个字符。

让 Friday 比较工作区内两个文件或目录时，`compare_paths` 按字节比较内容，列出从基线到目标新增、删除、修改和不变的文件，忽略元数据和空目录。遇到链接、凭据路径、不可读文件或超限时会报错，不会返回不完整的清单。每侧最多 2,048 项、8 MiB，输出上限 64 KiB。

普通任务每轮最多有 20 步可以调用工具，最后 3 步会提醒模型剩余次数。用完 20 步后，Friday 会再发起一次不带工具的请求，让模型根据已有证据回答，并说明哪些信息还没确认。

普通任务每轮限时 20 分钟。单次工具审批最多等待 2 分钟，等待时间计入整轮限时。剩余 2 分钟时停止等待审批，不再派发新工具，下一步用已有结果回答。已启动的工具和模型请求仍可能触及整轮限时。此时先用 `/trace` 检查执行情况，再用 `/continue` 继续。
