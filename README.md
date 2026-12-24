# local_agent

基于实验室 NVIDIA A100 80GB 与 `llama.cpp` 运行 **Muse-Glimmer-1.5-30B（Q4_K_M GGUF + DFlash2）** 的本地 Agent 运行时项目。

## 演进路线

1. **当前阶段（主力可用）**：在实验室 3 号 A100 启动 `llama-server`（端口 `18080`，模型别名 `Muse-Glimmer-1.5-30B`，8 槽 1M 统一 KV 池 / 单槽 512K / KV `q8_0` / DFlash2+N-gram），通过 Mac 常驻自愈 SSH 隧道在任意地点使用 **DSH 桌面端（4 档思考强度 `low/medium/high/xhigh`）或自带 WebUI**。
2. **下一阶段（自研 WebUI）**：基于本仓库的 `local_agent` 运行时（工具调用、SQLite 会话、512K 主上下文裁剪、最高 8 路 256K 并发子代理）开发独立 WebUI（预留本地隧道端口 `18081`），逐步取代自带的 DSH 桌面端。

## 目录结构

```text
local_agent/
├── api.py                          # CLI 入口（后续复用核心构建 WebUI 后端）
├── agent_loop.py                   # 异步非阻塞 Agent 主循环
├── llm_client.py                   # llama-server OpenAI 兼容流式客户端（含 reasoning_content）
├── context_manager.py              # 512K 中英文混合估算 + 工具调用原子裁剪
├── session_store.py                # SQLite (WAL 模式) 会话与事件存储
├── subagent_manager.py             # 受限并发子代理调度器（默认最高 8 路，单路 256K）
├── tool_registry.py                # 工具注册、校验与高风险确认机制
├── models.py                       # 统一消息、工具调用与事件数据结构
├── tools/
│   ├── filesystem.py               # 工作目录内 list_dir / search_text / read_file / write_file
│   └── shell.py                    # 强制确认的 shell 命令工具
├── start_desktop.sh                # 实验室服务器 llama-server 启动脚本 (GPU 3, :18080, MMQ + DFlash2/N-gram + FA + KV q8_0 + 8槽1M池/单槽512K + 32G RAM/12G 硬盘持久化缓存 + sim=0.35)
├── THROUGHPUT_STATUS.md            # A100 80GB 实测吞吐、首字延迟与并发缩放记录
├── QUALITY_EVAL.md                 # 各优化方案 PPL/KLD 无损性验证与标准基准 (GSM8K/MMLU-Pro/HumanEval/NIAH) 跑分报告
├── start_lab_agent_desktop.command # Mac 一键启动服务器模型并打开 WebUI
├── open_lab_agent_desktop.command  # Mac 一键打开已运行的 WebUI
├── scripts/
│   ├── benchmark.sh                # A100 吞吐与多槽位统一压测脚本
│   ├── bench_ttft_cache.py         # 冷预填充 TTFT / KV 缓存命中 TTFT / TPOT 指标脚本
│   ├── bench_subagent_concurrency.py # 16 路最大 Subagent 并发吞吐与 TTFT 分布压测脚本
│   ├── bench_p16.sh                # 16 槽统一 KV 池真并发对比脚本（开/关 DFlash-2）
│   ├── bench_p4_p8.sh              # 4 路与 8 路 Subagent 并发缩放对比脚本
│   ├── bench_quality.py            # GSM8K / MMLU-Pro / HumanEval / 32K NIAH 精度评测脚本
│   ├── bench_high_vs_hy4.py        # 严格单请求 high 档全基准评测脚本（含 Cold/Warm TTFT 与 TPS）
│   ├── run_quality_suite.sh        # Stage A (PPL/KLD) + Stage B (6套配置端到端基准) 自动化评测套件
│   └── gpu_reservation.py          # 可选显存预留工具
├── colab/
│   └── run_muse_glimmer_colab.ipynb # Google Colab (L4/A100) 备用算力一键启动 Notebook
├── tests/
│   └── test_local_agent.py         # 核心运行时单元测试
├── models/                         # 本地模型权重（已加入 .gitignore）
│   ├── Muse-Glimmer-1.5-30B.gguf
│   └── dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
└── logs/                           # 运行与压测日志（已加入 .gitignore）
```

## 快速开始

### 1. 启动模型服务（实验室 3 号 A100）

- **在 Mac 上一键启动并打开 WebUI**：运行 `start_lab_agent_desktop.command`（自动通过 ZeroTier/Tailscale 选路并在后台常驻隧道上打开 `http://127.0.0.1:18080`）。
- **在实验室服务器手动启动**：
  ```bash
  /mnt/data/xfh/local_agent/start_desktop.sh
  ```
- **DSH 桌面端 / `pi` 连接参数**：
  - Base URL: `http://127.0.0.1:18080/v1`（本机隧道）或 ZeroTier 转发地址 `http://10.249.169.157:18080/v1`
  - Model Name: `Muse-Glimmer-1.5-30B`
  - 上下文窗口 / 思考档位：`524288` (512K) / 4 档 (`low`, `medium`, `high`, `xhigh`，默认 `high`)
  - API Key: 由服务端 `.api_keys`（`--api-key-file`，已加入 `.gitignore`，支持一人一 Key 独立吊销）统一鉴权

### 2. 运行单元测试

```bash
cd /mnt/data/xfh
python3 -m unittest discover -s local_agent/tests -v
```

### 3. 运行吞吐与质量压测

```bash
cd /mnt/data/xfh/local_agent
./scripts/benchmark.sh all
./scripts/run_quality_suite.sh
```

### 4. Google Colab 备用算力（实验室 GPU 繁忙时使用）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cra2yboy/local_agent/blob/main/colab/run_muse_glimmer_colab.ipynb)

直接使用仓库中的 [`colab/run_muse_glimmer_colab.ipynb`](colab/run_muse_glimmer_colab.ipynb) 在 **Colab L4 (24GB)** 或 **A100 (40GB/80GB)** 上一键拉起与实验室最新优化完全对齐的 `Muse-Glimmer-1.5-30B-Uncensored (Q4_K_M)` + `DFlash-2/N-gram`：
- **全档位无损 KV `q8_0` + MMQ + 统一 KV 池硬件自适应**：
  - **L4 24GB**：单槽 **64K** + 无损 KV `q8_0`（已废弃有损 `q4_0`，~19.3 GiB）
  - **A100 40GB**：**4 槽 512K 统一 KV 池（单槽 256K）** + 无损 KV `q8_0`（~22.9 GiB）
  - **A100/H100 80GB**：**8 槽 1M 统一 KV 池（单槽 512K）** + 无损 KV `q8_0`（~27.8 GiB，与实验室生产 100% 一致）
- **DFlash-2 + N-gram 级联投机解码默认开启**：`draft-dflash2,ngram-mod,ngram-map-k4v` (`n_max=7`) + `--spec-draft-backend-sampling`。
- **HF 直拉权重 + Drive 复用二进制**：18.8 GB 权重通过 `hf_transfer` 直接拉取到 Colab 本地 SSD（0 占 Drive 空间），仅在 Google Drive 缓存 ~50 MB 的 `llama-server` 编译产物，后续重开实例 2 秒复用。
- **安全加密公网入口 + DSH 4 档思考片段**：通过 `cloudflared` 暴露 HTTPS `trycloudflare.com` 端点并强制校验 `--api-key`，启动后自动打印可直接粘贴进 DSH 桌面端的 4 档思考（`low / medium / high / xhigh`）配置。
