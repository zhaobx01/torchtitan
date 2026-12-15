# DeepSeek-V3 671B 减层基线技术报告（TorchTitan v0.4.0 · 8×BW1000 64G）

本目录是 **TorchTitan v0.4.0** 的零侵入外挂基线套件，目标是在单机 **8×Hygon BW1000（64 GiB/卡）** 平台上，保持 DeepSeek-V3 671B 核心架构维度不变的前提下，开展未经额外性能调优的 `B1~B4` 四组减层基准训练，验证训练可行性、真实显存/OOM 边界、端到端吞吐及全 8-Rank 计算与通信特征。

> **数据口径声明**：下文严格区分**实测数据**（200 步训练日志与全 8-Rank PyTorch Profiler Trace）、**理论估算**（按参数量公式推算）与**待验证结论**（推论或下阶段优化方向）。所有兼容性修复均为保障功能正确性所必需，不归类为额外性能优化；B1/B2 未采集 Profiler Trace，均如实标注不补造。

---

## 1. 实验环境与减层模型配置

### 1.1 软硬件环境与统一口径（实测）

| 维度 | 配置与口径 |
| :--- | :--- |
| **硬件平台** | 单机 8×Hygon BW1000（64 GiB HBM / 卡，总显存 512 GiB） |
| **运行容器** | `torchtitan-v040-dcu`（镜像 `42.228.13.241:5000/hcu/base_env/pytorch:2.15.0-dtk2610-rockylinux8.6-py3.12-20261123-1740`） |
| **框架与运行时** | TorchTitan v0.4.0（`/workspace/.venv-v040`），PyTorch `2.15.0+dtk2610`，HIP `7.2` |
| **硬件安全护栏** | `GPU_MAX_HW_QUEUES=4`，`PYTORCH_ALLOC_CONF="expandable_segments:False"` |
| **数据与训练超参** | 随机初始化；同源 `tests/assets/c4_test`（4.6 MB，200 步 Loss 下降仅反映记忆与数值健康）；`vocab=129280`、`SEQ=2048`、`BF16` 混合精度、`AdamW(lr=2.2e-4, betas=(0.9, 0.95), wd=0.1, fused=True)`、线性衰减（`warmup_steps=2`）；关闭 `torch.compile`、CUDA Graphs 与 Debug 日志（保留 FSDP2 默认异步预取） |
| **测速与剖析口径** | 正式基线均跑 200 步，排除前 20 步 Warmup 统计后 180 步（B1/B2 为 `log_freq=10` 含 18 采样点，B3/B4 为 `log_freq=1` 含 180 采样点）；MFU 统一按单卡 **312 TFLOPS** BF16 峰值折算；Profiler 由独立 16 步短跑采集全 8 Rank `ProfilerStep#14` |

### 1.2 保留的 671B 核心规格与 B1~B4 减层配置

完整 DeepSeek-V3 671B（61 层 × 256 专家）在 FP32 AdamW 下静态显存约 **10.5 TB**（`16 B/param`，理论估算），且 97.4% 参数集中在路由专家。本套件完整保留 671B 核心维度（`dim=7168`、`n_heads=128`、MLA `q_lora=1536 / kv_lora=512 / qk_nope=128 / qk_rope=64 / v=128`、`dense_ffn=18432`、`moe_ffn=2048`、1 个 Shared Expert、分组限制路由 8 组选 4 组 `top_k=8`、`vocab=129280` 与 YaRN RoPE），统一采用 `FSDP2 (ZeRO-3) + EP=8`：

| 实验组 | 配方别名 / 配置名 | 层结构 | 路由专家 | 总参数 / 激活参数 (理论) | 静态显存/卡 FP32 / BF16-Mom (理论) | 每卡微批 Token | 优化器 / 重计算 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **B1 (1D1M-256E)** | `b1` / `dsv3_a_2l_256e_ep8` | 1D + 1M (2L) | 256 | 13.94 B / 3.02 B | 27.9 / 20.9 GB | 4×2048 = 8192 | FP32 AdamW / 默认重计算（MoE 上投影 `w13`） |
| **B2 (1D7M-32E)** | `b2` / `dsv3_b_8l_32e_ep8` | 1D + 7M (8L) | 32 | 13.92 B / 6.52 B | 27.8 / 20.9 GB | 1×2048 = 2048 | FP32 AdamW / 默认重计算（MoE 上投影 `w13`） |
| **B3 (3D1M-256E)** | `b3` / `dsv3_3d1m_256e_ep8_bf16mom` | 3D + 1M (4L) | 256 | 15.11 B / 4.19 B | 30.2 / 22.7 GB | 1×2048 = 2048 | **BF16-Mom** / **无重计算** |
| **B4 (3D2M-256E)** | `b4` / `dsv3_3d2m_256e_ep8_bf16mom` | 3D + 2M (5L) | 256 | 26.62 B / 4.77 B | 53.2 / 39.9 GB | 1×2048 = 2048 | **BF16-Mom** / **无重计算** |

> **显存口径说明**：**BF16-Mom**（`moment_dtype="bfloat16"`）指将 AdamW 一/二阶矩状态（Moments）降为 BF16 存储、保留 FP32 主权重，单参数静态显存由 `16 B` 降至 `12 B`（省 25%）；上表“静态显存/卡”按 8 卡全参数均摊估算（FSDP2 视角）。`DefaultActivationRematConfig` 仅重计算 `*routed_experts.w13.*`，不重放 EP 通信。

---

## 2. 200 步正式基线结果与 OOM 边界（实测）

四组正式基线均跑满 200 步且正常退出（0 报错、0 NaN），下表汇总后 180 步稳态实测指标：

| 实验组 | 稳态窗 | Step Time 中位/均值/P95 (ms) | TPS/DCU 中位/均值 | TFLOPS/DCU | MFU (312TF 口径) | 峰值显存 Reserved | Loss (1→200) | 空专家短路次数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 (1D1M-256E)** | 21..200 (18 点) | **1350.5** / 1378.4 / 1511.6 | **6066.5** / 5960.2 | 82.40 / 80.96 | **26.41%** | 57.88 GiB (90.4%) | 12.36 → 2.74 | 33 |
| **B2 (1D7M-32E)** | 21..200 (18 点) | **1394.6** / 1403.5 / 1468.2 | **1468.5** / 1461.1 | 55.22 / 54.94 | **17.70%** | 54.68 GiB (85.4%) | 12.36 → 2.66 | 5205 |
| **B3 (3D1M-256E)** | 21..200 (180 点) | **780.5** / 784.7 / 820.1 | **2624.0** / 2612.2 | 56.65 / 56.39 | **18.16%** | **46.27 GiB (72.3%)** | 12.17 → 2.70 | 已防护 |
| **B4 (3D2M-256E)** | 21..200 (180 点) | **5165.2** / 5206.9 / 6969.6 | **396.5** / 414.3 | 10.15 / 10.61 | **3.25%** | 58.01 GiB (90.7%) | 12.13 → 2.74 | 已防护 |

> **OOM 边界实测记录（Tier 0 冒烟验证结论）**：
> - 在 FP32 AdamW + 无重计算下，`B3 (3D1M-256E)` 10 步冒烟通过（中位步时 806.9 ms，峰值显存 53.29 GiB）；
> - `B4 (3D2M-256E)` 跑完 step 1 后（已占 49.63 GiB）显存池达 **54.09 GiB**（47.46 GiB allocated + 6.63 GiB reserved），尝试再分配 **5.25 GiB** 失败（`torch.OutOfMemoryError`）。
> - 切换 **BF16-Mom** 后，`B3` 实测省 **~7.0 GiB**（理论 7.55 GB），`B4` 稳定跑通但峰值显存达 **58.01 GiB（90.7%）**，触发严重 Allocator 抖动（见第 3 节）。

---

## 3. 全 8-Rank PyTorch Profiler 计算与通信剖析（实测）

对 `B3`、`B4` 独立短跑 16 步（`wait=10, warmup=3, active=1`，采集稳态 `ProfilerStep#14` 全部 8 Rank 的 Chrome Trace），按 `record_param_comms` 与 DCU `Custom_Cijk_..._GG_..._UserArgs` 内核归类：

| 分析维度（跨 8 Rank） | **B3 (3D1M-256E)**（Step Wall 756.0 ~ 760.6 ms） | **B4 (3D2M-256E)**（Step Wall 5725.7 ~ 5731.1 ms） |
| :--- | :--- | :--- |
| **Regular GEMM (GPU 并集)** | 221.9 ~ 224.1 ms（8 卡高度均衡） | 219.5 ~ 233.0 ms（与 B3 基本一致） |
| **Grouped GEMM (GPU 并集)** | 均值 **17.23 ms**（4.07 ~ 37.31 ms，12 次/卡） | 均值 **34.74 ms**（7.51 ~ 73.00 ms，24 次/卡，2.0×） |
| **Attention (FlashMLA)** | 31.9 ~ 44.9 ms | 36.5 ~ 53.9 ms |
| **Memcpy / Memset** | 30.2 ~ 31.5 ms | 56.4 ~ 126.5 ms |
| **EP All-to-All 通信** | 均值 **43.25 ms**（16.31 ~ 61.10 ms，5 次） | 均值 **117.37 ms**（65.69 ~ 154.42 ms，10 次） |
| **FSDP2 AllGather** | **165.2 ~ 168.3 ms**（13 次） | **779.0 ~ 2194.6 ms**（15 次，最高暴涨 **13.1×**） |
| **FSDP2 ReduceScatter** | **130.6 ~ 149.4 ms**（7 次） | **1400.9 ~ 2887.8 ms**（8 次，最高暴涨 **19.3×**） |
| **专家负载不均衡 (max/mean)** | Grouped GEMM **2.17×**（最大/最小 **9.2×**）；All-to-All **1.41×** | Grouped GEMM **2.10×**（最大/最小 **9.7×**）；All-to-All **1.32×** |
| **计算通信重叠 (Overlap)** | **164.2 ~ 175.2 ms**（占通信 **44.5% ~ 51.1%**） | **172.2 ~ 233.6 ms**（占通信暴跌至 **4.4% ~ 6.3%**） |
| **GPU Bubble（设备空闲）** | **8.1 ~ 18.9 ms（1.1% ~ 2.5%）** | **812.3 ~ 2147.7 ms（14.2% ~ 37.5%）**（Rank 6 达 2.15 s） |
| **CPU 调度 / 同步 / Allocator** | Launch ~442 ms (1068 次) / Sync ~79.5 ms (71 次) | Rank 6 出现 **`hipFree` 3360 ms (30 次) + `hipMalloc` 1969 ms (30 次)**；Sync ~105 ms (87 次) |

### 核心瓶颈根因分析（源码与 Trace 实锤）

1. **B4 慢 6.62× 的直接根因（实测）**：关闭重计算时 B4 峰值显存达 **58.01 GiB（90.7%）**，受 `expandable_segments:False` 约束，每步 `aten::empty` 反复触发 PyTorch Caching Allocator 同步回收与重分配（30 次 `hipFree` 耗时 3.36 s + 30 次 `hipMalloc` 耗时 1.97 s）。8 张卡触发整理的时间错位，其余 7 卡全部堵死在 FSDP2 集合通信屏障中，导致通信时间虚高 12×~19×、GPU Bubble 达 37.5%。
2. **专家负载极度不均衡（实测）**：256 专家 + 分组限制路由下，单步 Grouped GEMM 跨 8 Rank 不均衡度达 **2.10× ~ 2.17×**（最忙卡与最闲卡相差 >9×），轻载卡在 EP All-to-All 中空等。
3. **通信暴露与 CPU 同步（实测）**：B3 无显存抖动时，FSDP2 通信重叠率约 47%，仍有 160~208 ms 纯通信暴露；stock EP token dispatcher 每次 `token_count_exchange` 触发 D2H `hipStreamSynchronize`（每步 71~87 次，约 80~105 ms）。

---

## 4. 已解决的 Bug、源码级根因与兼容性适配

| # | 现象 | 触发条件 | 源码级根因 | 零侵入修复方案 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `torch._grouped_mm` 报 `unsupported layout in 2d/3d` | `EP=8` + 分组路由（8 选 4），某卡本地全部专家分到 0 token（`R=0`） | DCU/ROCm 后端 `_grouped_mm` 不支持总行数 `R=0`（B2 200 步触发 5205 次） | [debug_patches.py](debug_patches.py) 类级 monkeypatch `GroupedLinear._grouped_mm`，`R=0` 时短路返回 `(0, O)` |
| 2 | v1 短路后 NCCL 100 s 超时、全体 SIGABRT | 某卡走 `new_zeros((0, O))` 短路 | `new_zeros` 脱离 `input_RI` 计算图，反向跳过 `combine` 少发一次 `all_to_all` 引发死锁，且权重 `.grad=None` 破坏 FSDP2 账本 | v2 构造同时锚定 `input_RI` 与 `weight_EOI` 的零值广播乘积，保证反向产生合法零梯度与对称通信 |
| 3 | 高频短路日志干扰测速 | B2 / 小 batch 频繁触发 `R=0` | 每次短路同步 `print(..., flush=True)` 拖慢主循环 | 改为进程内计数，仅首次打印 1 行 + `atexit` 汇总（设 `TITAN_VERBOSE_GROUPED_MM_FIX=1` 可恢复逐次打印） |
| 4 | B2 第 1 步 OOM | 7 层 MoE + `4×2048` 微批 | 离线估算漏算多层 MoE 激活与通信缓冲 | 增加 `tokens_per_rank_multiplier`，B2/B3/B4 统一用 `1×2048` |
| 5 | `--check` 对 EP=1 误报 223 GB | `EP=1` 纯 FSDP2 变体 | 原估算分母误用 `max(ep, 1)` | 固定除以 world size（8）并区分 FP32 (16 B/p) 与 BF16-Mom (12 B/p) |
| 6 | 导入 `RuntimeWarning` 与相对路径错 | `python -m` 体检与 3 级子目录脚本 | `__init__.py` 提前 re-export 目标模块；`REPO_ROOT` 只回退 2 级 | 清空 `__init__.py`；修正 `REPO_ROOT` 为 `../../..` |

---

## 5. 结论、待验证项与跨框架参考

### 已验证结论（实测）
1. 单机 8×BW1000 64G 上，TorchTitan v0.4.0 可零侵入稳定跑通 `B1~B4` 全部四组减层模型，200 步 0 NaN，Loss 一致收敛至 `2.66 ~ 2.74`。
2. 在无显存抖动的严格同口径 `B3 (3D1M-256E)` 上，TorchTitan 中位步时 **780.5 ms**（MFU 18.16%，峰值显存 46.27 GiB），凭借 FlashMLA 优势（快 2.86×）与 FSDP2 默认异步通信重叠（~47%）领先关闭 `--overlap-*` 的 Megatron 基线 4.4%。
3. `B4 (3D2M-256E)` 峰值显存触及 90.7% 红线引发 5.33 s/步 Allocator 风暴，经集合通信屏障放大为 **6.62×** 步时退化。

### 待验证方向与遗留问题
1. **P0（待验证）**：对 `B4` 开启预置轻量选择性重计算（`dsv3_3d2m_256e_ep8_bf16mom_remat`，仅重计算 MoE `w13`）将显存压至 <80%，预计消除 Allocator 风暴并恢复 **4×~5×** 步时。
2. **P1（待验证）**：评估扩大有效 Batch Size、`torch.compile`、异步 EP dispatcher 与动态偏置负载均衡（降低 2×~3× 路由倾斜）。
3. **遗留项**：B1/B2 尚未补采全 8-Rank Profiler Trace；回退配置 `dsv3_b_8l_32e_ep1` 未同步传 `tokens_per_rank_multiplier=1`。


---

## 6. 复现命令与产物路径索引

### 常用命令（容器 `torchtitan-v040-dcu` 内）

```bash
cd /workspace/torchtitan-v0.4.0
# 离线配置体检（不占卡）
bash ../dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --check
# 复现 B1 / B2（200 步正式基线）
bash ../dcu_adapt/deepseek_v3/scripts/run_reduced.sh b1 --steps 200
bash ../dcu_adapt/deepseek_v3/scripts/run_reduced.sh b2 --steps 200
# 复现 B3 / B4（200 步正式基线 + 16 步全 8-Rank Profiler）
bash ../dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --bench --tier 1
bash ../dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --profile --tier 1
```

### 产物存储路径（清理整合后）

| 类别 | 路径 |
| :--- | :--- |
| 配方与兼容性补丁 | `dcu_adapt/deepseek_v3/reduced_recipe.py`、`debug_patches.py` |
| 启动与分析脚本 | `dcu_adapt/deepseek_v3/scripts/{preflight.sh,run_reduced.sh,run_3d_baseline.sh,summarize.py,summarize_3d_baseline.py,analyze_8rank_profile.py}` |
| B1 / B2 正式 200 步日志与汇总 | `dcu_adapt/deepseek_v3/results/A/20261213_001932/`、`results/B/20261213_003526/`、`results/summary.{md,json}` |
| B3 / B4 正式 200 步日志与汇总 | `dcu_adapt/deepseek_v3/results/baseline_3d/tier1/bench/`、`results/baseline_3d/baseline_summary.{md,json}` |
| B3 / B4 全 8-Rank Traces 与剖析 | `dcu_adapt/deepseek_v3/results/baseline_3d/tier1/profile/*/profiling/traces/iteration_14/rank{0..7}_trace.json.gz` 及 `profile_summary.{md,json}` |
