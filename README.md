# llmS

**English** | [中文](#中文)

A local **multi-line llama.cpp manager and router**. One exe that is a desktop GUI, a resident service, and an OpenAI-compatible local endpoint.

## Download

Prebuilt single-file Windows x64 binary: [Releases](https://github.com/aorucshiea/llmS/releases/latest) — `llmS.exe`, no installer required.

## Features

- **Model library**: scans GGUF files, quantization/param badges, VRAM estimates, LM Studio-style load dialog
- **Model download**: search Hugging Face (or the hf-mirror mirror), pick a GGUF file, download with live progress into your model directory
- **Multiple lines**: register several llama.cpp builds/arg sets, bind models to a line, auto-start backends
- **Chat**: streaming output, reasoning, image input, send queue, turn navigation, trace view
- **Tool calling**: plugins and MCP servers provide tools; calls are approved by the user, results are fed back to the model automatically
- **Plugins**: `plugin.json` + JSON-RPC child process; add / enable / disable / test launch
- **Automations**: interval / daily / weekly / cron / one-shot, creates a session and sends the prompt when due
- **Workspaces**: project directories own their sessions; sidebar filters by workspace
- **Server page**: OpenAI-compatible endpoints, built-in web UI, backend logs
- **Sampling**: full llama.cpp sampling and penalty parameters, custom JSON overrides

![Model download](docs/model_download.png)

## Build

Requires Rust (2021 edition) and a C toolchain (Windows GNU or MSVC).

```bash
cargo build --release
```

Output: `target/release/llmS.exe` (starts the GUI with no arguments).

## CLI

```text
llmS gui                          start the GUI
llmS serve [--port <n>]           start the router service and web UI
llmS list / models / lines        inspect lines, models and bindings
llmS add <name> <exe> [--arg ...] register a line
llmS bind <model-id> <line>       bind a model to a line
llmS chat <message...>            single-turn chat
llmS chat repl                    interactive multi-turn chat
llmS help                         full command list
```

## Data directory

Defaults to `%USERPROFILE%\.llama\`:

| File | Purpose |
| --- | --- |
| `lines.json` | lines, model bindings, parameter overrides |
| `plugins.json` | plugin registry (dir / enabled / config) |
| `plugins/<id>/plugin.json` | plugin manifest |
| `mcp.json` | MCP stdio servers |
| `permissions.json` | tools allowed "always" |
| `schedules.json` | automations and run history |
| `workspaces.json` | workspaces and session ownership |
| `chats/` | conversation records |

## Plugin protocol

A plugin is a directory with a `plugin.json`:

```json
{
  "id": "workspace-tools",
  "name": "Workspace Tools",
  "version": "1.0.0",
  "description": "Workspace file tools",
  "entry": ["node", "main.js"],
  "protocol": "jsonrpc-stdio",
  "capabilities": ["tools"],
  "config": {}
}
```

The plugin process speaks newline-delimited JSON-RPC:

- host → `initialize {protocol:1, home, plugin, config}`
- host → `ping`
- host → `tools/list`, returns `{"tools":[{"name","description","inputSchema"}]}`
- host → `tools/call {name, arguments}`, returns `{"content":[{"type":"text","text":"..."}]}`
- host → `shutdown`

## MCP

`%USERPROFILE%\.llama\mcp.json`:

```json
{
  "servers": [
    {
      "name": "fs",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "D:\\code"]
    }
  ]
}
```

Tool calling requires a llama.cpp backend with tools support (`--jinja` in the launch args).

## License

[MIT](LICENSE)

---

## 中文

**llmS** 是本地 **llama.cpp 多线路管理器与路由器**。一个 exe 同时是桌面 GUI、常驻服务，以及一个兼容 OpenAI 的本地端点。

## 下载

Windows x64 单文件版本：[Releases](https://github.com/aorucshiea/llmS/releases/latest) —— 直接运行 `llmS.exe`，无需安装。

## 功能

- **模型库**：扫描 GGUF、量化/参数徽章、显存估算、LM Studio 风格加载弹窗
- **模型下载**：搜索 Hugging Face（或 hf-mirror 镜像），选 GGUF 文件带进度下载到模型目录
- **多线路**：登记多个 llama.cpp 版本/参数组合，按模型绑定线路，自动拉起后端
- **对话**：流式输出、思考过程、图片输入、待发送队列、轮次导航、轨迹视图
- **工具调用**：插件与 MCP 提供工具，模型请求后经审批执行，结果自动回给模型继续
- **插件**：`plugin.json` + JSON-RPC 子进程，支持添加/启停/测试启动
- **自动化任务**：间隔 / 每天 / 每周 / cron / 指定时间，到点自动新建会话并发送提示词
- **工作区**：项目目录 + 会话归属，侧栏按工作区过滤
- **服务页**：OpenAI 兼容端点、内置网页界面、后端日志
- **采样**：完整 llama.cpp 采样与惩罚参数，支持自定义 JSON 覆盖

## 构建

需要 Rust（2021 edition）与 C 工具链（Windows GNU 或 MSVC 均可）。

```bash
cargo build --release
```

产物：`target/release/llmS.exe`（无参数启动图形界面）。

## 命令行

```text
llmS gui                          启动图形界面
llmS serve [--port <n>]           启动路由服务与网页界面
llmS list / models / lines        查看线路、模型与绑定
llmS add <名字> <exe> [--arg ...] 登记线路
llmS bind <模型id> <线路名>        指定模型走哪条线路
llmS chat <消息...>               单轮对话
llmS chat repl                    交互式多轮对话
llmS help                         完整命令列表
```

## 数据目录

默认位于 `%USERPROFILE%\.llama\`：

| 文件 | 用途 |
| --- | --- |
| `lines.json` | 线路、模型绑定、参数覆盖 |
| `plugins.json` | 插件注册表（目录 / 启用状态 / 配置） |
| `plugins/<id>/plugin.json` | 插件清单 |
| `mcp.json` | MCP stdio 服务列表 |
| `permissions.json` | 工具「始终允许」记录 |
| `schedules.json` | 自动化任务与运行历史 |
| `workspaces.json` | 工作区（项目目录）与会话归属 |
| `chats/` | 会话记录 |

## 插件协议

插件是一个目录，加一个 `plugin.json`：

```json
{
  "id": "workspace-tools",
  "name": "Workspace Tools",
  "version": "1.0.0",
  "description": "工作区文件工具",
  "entry": ["node", "main.js"],
  "protocol": "jsonrpc-stdio",
  "capabilities": ["tools"],
  "config": {}
}
```

插件进程通过换行分隔的 JSON-RPC 与宿主通信：

- 宿主 → `initialize {protocol:1, home, plugin, config}`
- 宿主 → `ping`
- 宿主 → `tools/list`，返回 `{"tools":[{"name","description","inputSchema"}]}`
- 宿主 → `tools/call {name, arguments}`，返回 `{"content":[{"type":"text","text":"..."}]}`
- 宿主 → `shutdown`

## MCP

`%USERPROFILE%\.llama\mcp.json`：

```json
{
  "servers": [
    {
      "name": "fs",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "D:\\code"]
    }
  ]
}
```

工具调用需要后端 llama.cpp 支持 tools（启动参数带 `--jinja`）。

## 许可

[MIT](LICENSE)
