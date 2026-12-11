# TorchTitan v0.4.0 海光 DCU 零侵入适配与调优复现套件

本分支仅包含外挂适配套件 `dcu_adapt/`（不含 TorchTitan 源码），由 `setup_env.sh` 在目标服务器节点上自动拉取官方 `pytorch/torchtitan` **`v0.4.0`**，实现零源码侵入适配、新节点体检及 Qwen3-8B 基线与调优结果复现。

---

## 新服务器节点 4 步快速复现

### 1. 拉取本分支并启动 DCU 容器（宿主机）

```bash
git clone -b feat/dcu-v0.4.0 https://github.com/zhaobx01/torchtitan.git torchtitan-dcu
cd torchtitan-dcu

# 传入当前节点可用的海光 PyTorch + DTK 镜像（如有代理可先 export HTTP_PROXY/HTTPS_PROXY）
IMAGE=<your-hygon-pytorch-dtk-image> bash dcu_adapt/scripts/start_container.sh
docker exec -it torchtitan-v040-dcu bash
```

### 2. 容器内一键拉取 TorchTitan v0.4.0 并搭建隔离环境

```bash
cd /workspace
bash dcu_adapt/scripts/setup_env.sh
```

> `setup_env.sh` 会自动执行：
> 1. `git clone --depth 1 --branch v0.4.0 https://github.com/pytorch/torchtitan.git torchtitan-v0.4.0`（支持通过 `TITAN_REPO_URL` / `TITAN_TAG` 指定镜像源）；
> 2. 快照并动态锁定镜像预装的 `torch / triton / flash_attn / torchvision / torchaudio / apex` 版本；
> 3. 创建 `.venv-v040`、安装缺失依赖与 `torchao`、editable 安装 `torchtitan-v0.4.0`、写入 `sitecustomize.py`（仅 `TORCHTITAN_DCU_COMPAT=1` 时生效）；
> 4. 校验所有预装 `+dtk` 包未被覆盖。

### 3. 新节点体检与基础回归测试

```bash
# 快速核心验收（~5 min：环境、varlen_attn、核心算子、8 卡通信与框架核心）
bash dcu_adapt/scripts/run_tests.sh --quick

# 如需全量官方回归或 Triton/Compile 校验：
# bash dcu_adapt/scripts/run_tests.sh --full
# bash dcu_adapt/scripts/run_tests.sh --retest-triton
```

### 4. 一键复现适配基线与已验证调优结果

```bash
# 200 步正式验收（自动生成 fixed_2048.jsonl，依次跑 T3 基线 + T_opt_A_gbs8 + T_opt_B_g120 + T_opt_B_peak_g128）
bash dcu_adapt/scripts/run_titan_tuning.sh --stage verify

# 如需 40 步快速摸底：
bash dcu_adapt/scripts/run_titan_tuning.sh --stage verify --steps 40
```

完成后自动在 `dcu_adapt/results/titan_tuning_stage_verify/summary.md` 生成各组步时、单卡吞吐（`tok/s/GPU`）、对齐算力（`TFLOP/s`）、峰值显存与 Loss 汇总表。
