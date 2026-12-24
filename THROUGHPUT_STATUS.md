# Muse-Glimmer-1.5-30B (Q4_K_M) A100 80GB 实测吞吐记录

- **测试日期**：2026-12-24
- **测试硬件**：NVIDIA A100 80GB PCIe（物理 GPU 3，NUMA Node 1，`taskset -c 28-55`，CUDA 12.4.131，Driver 13.3）
- **测试环境说明**：测试期间 GPU 3 上存在他人常驻 9.4 GB `llm-compress` 进程（已用 `ALLOW_SHARED_GPU=1` 避让，未触碰）；完整日志见 `logs/bench_all_20261224-171510.log`。
- **模型权重**：`Muse-Glimmer-1.5-30B.gguf`（15.76 GiB, Q4_K_M）+ `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1.75 GiB, INT4 QAT）

## 1. Stage 1.1：`llama-bench` 裸卡基线（无 DFlash，-p 512 -n 256 -fa 1 -ngl 999 -t 16）

| 构建版本 | 编译特性 | `pp512` (tok/s) | `tg256` (tok/s) |
|---|---|---:|---:|
| `build-cuda124b`（原构建） | CUDA 12.4 默认 | `885.10 ± 16.40` | `29.63 ± 0.25` |
| `build-cuda124-mmq`（MMQ 旁路构建） | `GGML_CUDA_FORCE_MMQ=ON` + `CUDA_GRAPHS=ON` + `FA_QUANTS=all` + `sm_80` | `888.14 ± 33.47` | `29.58 ± 0.26` |

> 说明：单 token（`bs=1`）解码时两版都走 `MMVQ` 内核，因此裸卡基线基本一致；开启 DFlash-2 后每次并行验证 `n_max+1 = 8` 个 token，`MMQ` 旁路构建的优势立刻显现（+7.0% ~ +8.6%）。

## 2. Stage 1.2：`llama-server` 完整优化矩阵（`--flash-attn on`）

| 组别 | 构建 | 投机解码策略 | KV | 槽位 / 上下文 | `tech n=256` | `code n=256` | `tech n=512` | 草稿接受率 (`n=512`) | `llama-server` 净显存 |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `orig_no_dflash` | `cuda124b` | 无 | `f16` | 1 / 256K | 28.7 t/s | 28.6 t/s | 28.7 t/s | 0.0% | ~19.7 GB |
| `mmq_no_dflash` | `cuda124-mmq` | 无 | `f16` | 1 / 256K | 28.6 t/s | 28.8 t/s | 28.6 t/s | 0.0% | ~19.7 GB |
| `orig_dflash_n7` | `cuda124b` | `draft-dflash2` (n=7) | `f16` | 1 / 256K | 104.1 t/s | 67.4 t/s | 136.0 t/s | 66.8% | ~21.9 GB |
| `mmq_dflash_n7` | `cuda124-mmq` | `draft-dflash2` (n=7) | `f16` | 1 / 256K | 111.4 t/s | 73.2 t/s | 137.2 t/s | 66.8% | ~21.9 GB |
| `dflash_n6` | `cuda124-mmq` | `draft-dflash2` (n=6) | `f16` | 1 / 256K | 112.2 t/s | 71.9 t/s | 132.0 t/s | 75.6% | ~21.9 GB |
| `dflash_n8` | `cuda124-mmq` | `draft-dflash2` (n=8) | `f16` | 1 / 256K | 104.2 t/s | 67.0 t/s | 130.3 t/s | 64.9% | ~21.9 GB |
| `dflash_n10` | `cuda124-mmq` | `draft-dflash2` (n=10) | `f16` | 1 / 256K | 114.2 t/s | 67.9 t/s | 135.1 t/s | 54.3% | ~21.9 GB |
| `dflash_n7_bksamp` | `cuda124-mmq` | `draft-dflash2` (n=7) + bksamp | `f16` | 1 / 256K | 108.2 t/s | 73.5 t/s | 136.7 t/s | 66.8% | ~21.9 GB |
| **`dflash_ngram_n7`** | **`cuda124-mmq`** | **`draft-dflash2,ngram-mod,ngram-map-k4v` (n=7) + bksamp** | **`f16`** | **1 / 256K** | **138.4 t/s** | **77.5 t/s** | **260.6 t/s** | **74.5%** | **~21.9 GB** |
| **`dflash_n7_kvq8`** | **`cuda124-mmq`** | `draft-dflash2` (n=7) + bksamp | **`q8_0`** | 1 / 256K | **117.6 t/s** | **75.7 t/s** | **138.4 t/s** | **73.5%** | **~20.5 GB** |
| `slot2_128k_kvq8` | `cuda124-mmq` | `draft-dflash2` (n=7) + bksamp | `q8_0` | 2 / 128K | 115.3 t/s | 69.1 t/s | 137.7 t/s | 73.5% | ~19.5 GB |

## 3. Stage 1.3：独占 3 号卡冷预填充首字（Cold TTFT）、KV 缓存命中首字（Warm TTFT）与满血生成指标

> 在他人 9.4 GB 进程退出、3 号 A100 进入 **100% 独占状态** 后，直接针对线上固化配置（`build-cuda124-mmq` + `draft-dflash2,ngram-mod,ngram-map-k4v` + `n_max=7` + `--spec-draft-backend-sampling` + `--flash-attn on` + `KV q8_0` + `ctx=262144` + `taskset -c 28-55`）使用 `scripts/bench_ttft_cache.py` 以 `stream=true` 实测（完整 JSON 见 `logs/ttft_cache_solo.json`）。

### 3.1 冷预填充 vs KV Cache 命中首字延迟

| 场景 | 缓存命中 (`cache_n`) | 新算 Token (`prompt_n`) | 预填充速率 (PP) | **端到端首字延迟 (TTFT)** | 对比冷启动提速 | 生成速率 (TG) | 单 Token 间隔 (TPOT/ITL) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cold ~512** | 1 | 515 | 1,333.4 t/s | **394.3 ms** | 基线 | 368.3 t/s | 2.7 ms |
| **Cold ~4K** | 1 | 4,335 | 1,432.3 t/s | **3,112.7 ms** (3.11 s) | 基线 | 138.0 t/s | 7.2 ms |
| **Warm ~4K Hit** | **4,324** | 17 | 130.4 t/s | **144.2 ms** | **21.6x** | 101.3 t/s | 9.9 ms |
| **Cold ~16K** | 1 | 17,368 | 1,438.6 t/s | **12,297.0 ms** (12.30 s) | 基线 | 153.7 t/s | 6.5 ms |
| **Warm ~16K Hit** | **17,357** | 17 | 130.9 t/s | **224.1 ms** | **54.9x** | 148.9 t/s | 6.7 ms |
| **Cold ~32K** | 1 | 34,812 | 1,426.4 t/s | **24,678.0 ms** (24.68 s) | 基线 | 147.6 t/s | 6.8 ms |
| **Warm ~32K Hit** | **34,801** | 17 | 128.5 t/s | **330.5 ms** | **74.7x** | 395.6 t/s | 2.5 ms |
| **Cold ~256K** | 1 | **255,998** | **1,114.2 t/s** | **230,530.5 ms** (230.5 s / 3m50s) | 基线 | **96.4 t/s** | 10.4 ms |
| **Warm ~256K Hit** | **255,987** | 17 | 96.9 t/s | **814.8 ms** (0.81 s) | **282.9x** | **88.7 t/s** | 11.3 ms |

> 说明：
> - 4K → 35K 冷预填充吞吐稳定保持在 **~1,430 tok/s**，即使拉满到 **256K（255,998 tokens）** 预填充仍维持 **1,114.2 tok/s**、显存峰值仅增加 `134 MiB`（58,897 → 59,031 MiB），256K 满上下文解码仍可达 **96.4 tok/s**（受益于 39/52 层滑动窗口注意力 + `--flash-attn on`）。
> - 在 512 token 极短上下文场景下（`Warm ~512`），`llama-server` 槽位检查点策略未命中整段缓存（`cache_n=1`，TTFT `406.4 ms`）；进入真实 Agent / DSH 4K–256K 多轮会话后，KV 前缀命中率达 **99.6%–99.99%**，**256K 满上下文首字延迟直接从 230.5 秒压到 814.8 ms（提速 282.9 倍）**。

### 3.2 独占满血生成吞吐与投机解码（`stream=true`, `cache_prompt=false`）

| 测试用例 | 端到端 TTFT | 预填充 PP | **生成吞吐 (TG)** | 单 Token 间隔 (TPOT) | 草稿接受率 (`accepted / draft`) |
|---|---:|---:|---:|---:|---:|
| `tech_256` | 184.6 ms | 384.3 t/s | **256.0 t/s** | **3.9 ms/tok** | 60.7% (`227/374`) |
| `code_256` | 84.3 ms | 422.2 t/s | **117.7 t/s** | **8.5 ms/tok** | 28.5% (`169/594`) |
| `tech_512` | 84.0 ms | 433.8 t/s | **433.3 t/s** | **2.3 ms/tok** | 84.4% (`488/578`) |

### 3.3 Mac 端跨 ZeroTier 常驻隧道端到端实测（DSH 同款 `/v1/chat/completions`）

- 链路：`Mac (127.0.0.1:18080)` → ZeroTier P2P (`~18 ms`) → Windows 跳板 → 实验室 GPU 3
- 实测（128 tokens 流式返回含 `reasoning_content`）：**端到端 TTFT = `353.2 ms`**，总耗时 `1,288.1 ms`（125 chunks，端到端有效速率 ~134 tok/s）。

## 4. Stage 1.4：最大 Subagent 并发上限（`N = 16`）并发吞吐实测

- **代码配置上限**：`local_agent/subagent_manager.py` 硬上限 `max_concurrency = min(16, max(1, ...))`（默认 `16`，每子代理 `65,536` tokens，`max_tokens=2048`）；`api.py` 默认 `--subagent-concurrency 16`。
- **测试负载**：`scripts/bench_subagent_concurrency.py` 同时发射 **16 路并发流式请求**，每路 ~750 token 上下文 + `n_predict=256`（合计生成 `4,096` tokens + 新算 `~12,150` prompt tokens），分别测试独立前缀（`unique`）与共享系统前缀（`shared`）。

| 服务端配置 | `llama-server` 净显存 | 测试模式 (`N=16`) | 总耗时 | **聚合生成吞吐 (Agg TG)** | 含预填充总吞吐 | 单路生成速率 (avg / min~max) | TTFT P50 | TTFT P95 / Max | 单人独享回归 (`tech_256` / `code_256` / `tech_512`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `--parallel 1` + DFlash2/N-gram（当前线上） | 20.4 GB | 独立前缀 (`unique`) | 38.21 s | **107.2 t/s** | 425.8 t/s | 181.1 (81~380) t/s | 21.13 s | 35.79 / 37.51 s | **256.0 / 117.7 / 433.3 t/s** |
| `--parallel 1` + DFlash2/N-gram（当前线上） | 20.4 GB | 共享前缀 (`shared`) | 28.03 s | **146.1 t/s** | 448.2 t/s | 226.2 (113~572) t/s | 12.20 s | 25.13 / 27.02 s | **256.0 / 117.7 / 433.3 t/s** |
| **`--parallel 16` + DFlash2/N-gram**（512K 统一 KV 池 + 每槽 256K） | **24.0 GB** | 独立前缀 (`unique`) | **23.40 s** | **175.0 t/s** | **695.9 t/s** | 27.6 (13~58) t/s | **7.38 s** | **9.65 / 9.65 s** | **253.9 / 114.1 / 421.2 t/s**（仅 -1~3%） |
| **`--parallel 16` + DFlash2/N-gram**（512K 统一 KV 池 + 每槽 256K） | **24.0 GB** | 共享前缀 (`shared`) | **21.13 s** | **193.8 t/s** | **767.6 t/s** | 33.0 (19~71) t/s | **8.28 s** | **10.18 / 10.45 s** | **253.9 / 114.1 / 421.2 t/s**（仅 -1~3%） |
| `--parallel 16` 无 DFlash（纯 16 路 MMQ 连续批处理） | 21.3 GB | 独立前缀 (`unique`) | **18.53 s** | **221.0 t/s** | **876.9 t/s** | 21.8 (17~26) t/s | **6.56 s** | **8.50 / 8.50 s** | 无投机解码（单路降约 3–5×） |
| `--parallel 16` 无 DFlash（纯 16 路 MMQ 连续批处理） | 21.3 GB | 共享前缀 (`shared`) | **18.78 s** | **218.0 t/s** | **862.6 t/s** | 22.0 (18~25) t/s | **7.73 s** | **8.57 / 8.61 s** | 无投机解码（单路降约 3–5×） |

### 4.1 4 路与 8 路 Subagent 并发缩放实测（`scripts/bench_p4_p8.sh`，均开启 `MMQ + DFlash2/N-gram + FA + KV q8_0`）

| 并发规模 | 服务端配置 | 净显存 | 测试模式 | 总耗时 | **聚合生成 (Agg TG)** | 含预填充总吞吐 | 单路速率 (avg / min~max) | TTFT P50 | TTFT P95 / Max | 单人独享回归 (`tech_256` / `code_256` / `tech_512`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **N = 4** | `--parallel 1`（单槽排队） | 20.4 GB | `unique` | 11.00 s | 93.1 t/s | 370.1 t/s | 133.8 (79~172) t/s | 4.85 s | 9.09 / 9.50 s | 256.0 / 117.7 / 433.3 t/s |
| **N = 4** | **`--parallel 4`**（512K 池） | **22.9 GB** | `unique` | **7.83 s** | **130.8 t/s** | **520.2 t/s** | **105.4 (48~198) t/s** | **2.68 s** | **2.69 / 2.69 s** | **248.8 / 116.0 / 430.5 t/s** |
| **N = 4** | `--parallel 1`（单槽排队） | 20.4 GB | `shared` | 8.71 s | 117.6 t/s | 383.0 t/s | 151.7 (125~189) t/s | 3.62 s | 6.66 / 6.99 s | 256.0 / 117.7 / 433.3 t/s |
| **N = 4** | **`--parallel 4`**（512K 池） | **22.9 GB** | `shared` | **7.03 s** | **145.7 t/s** | **578.0 t/s** | **75.4 (54~111) t/s** | **2.26 s** | **2.26 / 2.26 s** | **248.8 / 116.0 / 430.5 t/s** |
| **N = 4** | **`--parallel 8`**（跑 4 路） | **23.3 GB** | `shared` | **6.29 s** | **162.7 t/s** | **644.9 t/s** | **80.1 (65~93) t/s** | **2.39 s** | **2.39 / 2.39 s** | **245.1 / 114.9 / 428.6 t/s** |
| **N = 8** | `--parallel 1`（单槽排队） | 20.4 GB | `unique` | 17.42 s | 117.6 t/s | 467.2 t/s | 193.8 (98~346) t/s | 7.09 s | 14.26 / 15.18 s | 256.0 / 117.7 / 433.3 t/s |
| **N = 8** | **`--parallel 8`**（512K 池） | **23.3 GB** | `unique` | **11.73 s** | **174.5 t/s** | **696.3 t/s** | **53.1 (32~93) t/s** | **4.31 s** | **4.92 / 4.92 s** | **245.1 / 114.9 / 428.6 t/s** |
| **N = 8** | `--parallel 1`（单槽排队） | 20.4 GB | `shared` | 14.31 s | 143.1 t/s | 448.3 t/s | 211.2 (124~352) t/s | 6.91 s | 12.02 / 12.71 s | 256.0 / 117.7 / 433.3 t/s |
| **N = 8** | **`--parallel 8`**（512K 池） | **23.3 GB** | `shared` | **11.94 s** | **171.5 t/s** | **679.6 t/s** | **60.6 (34~126) t/s** | **4.73 s** | **5.42 / 5.65 s** | **245.1 / 114.9 / 428.6 t/s** |

> 关键结论：
> 1. **16 路满并发理论峰值**：纯 16 路 MMQ 连续批处理可达 **221.0 tok/s 聚合生成吞吐**（含预填充 **876.9 tok/s**），但会牺牲日常单人交互速度；
> 2. **4 路与 8 路甜点拐点**：在 **8 路** 并发时，带 DFlash2/N-gram 的聚合吞吐（**174.5 t/s** / 含 PP **696.3 t/s**）就已接近 16 路拐点，且每路仍能保持 **53–61 t/s** 的流畅输出（Max 首字 **4.9–5.7 s**）；**4 路** 时每路更可达 **75–105 t/s**（Max 首字仅 **2.26–2.69 s**）。
> 3. **兼顾单人极速 + 4/8/16 路全档并发的最优全能配置**：`--parallel 16 --ctx-size 524288 --kv-unified --kv-unified-per-slot 262144` + `DFlash2/N-gram` —— 显存仅增 **3.6 GB**，向下完全兼容 1 / 4 / 8 路高速表现，同时爆发 16 路子代理时不排队。

## 5. 线上固化配置（已写入 `start_desktop.sh`，8 槽 1M 统一池 / 单槽 512K 全能档）

- **默认二进制**：`/mnt/data/xfh/llama.cpp/build-cuda124-mmq/bin/llama-server`
- **默认 GPU / NUMA**：`CUDA_VISIBLE_DEVICES=3` + `taskset -c 28-55`
- **默认上下文 / 并发槽位 / 注意力 / KV**：`--ctx-size 1048576 --parallel 8 --kv-unified --kv-unified-per-slot 524288 --flash-attn on -ctk q8_0 -ctv q8_0`（实测净显存 **27,846 MiB / 27.2 GiB**；单人主代理满血 **512K**，最高 **8 路 256K** Subagent 共享 **1M** 统一 KV 池）
- **默认投机解码**：`--spec-type draft-dflash2,ngram-mod,ngram-map-k4v --spec-draft-n-max 7 --spec-draft-backend-sampling`
- **防抢占显存占位**：`scripts/gpu_reservation.py --mib 31654`（实测 **32,070 MiB**，与 `llama-server` 合计 **60,009 MiB ≈ 60.0 GB / 80 GB**，0% 算力开销）
- **精度无损认证**：详见 `QUALITY_EVAL.md`（164 题 GSM8K/MMLU-Pro/HumanEval/32K-NIAH 四项均分 **96.58%**，优于基线 `96.17%`，零系统性掉分）
