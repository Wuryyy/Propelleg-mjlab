# PropelLeg mjlab — V4 纯 mjlab 强化学习训练仓库

面向 PropelLeg V4（并联五连杆轮腿 + 后大腿固连双旋翼）机器人的全新精简版 **mjlab + MuJoCo Warp** 训练仓库。彻底剥离历史 Isaac Lab / USD 依赖与冻结实验脚本，统一采用 **32×5 观测契约**、**非对称 VelocityPPO** 与 **自包含 ONNX 部署导出**。

---

## 一、仓库结构

```text
propelleg_mjlab/
├── assets/propelleg_v4/         # 唯一 V4 资产真值源 (model.xml, meshes/, geometry/motors/calibration/loops/zero)
├── src/propelleg_rl/
│   ├── assets.py                # 资产加载、JOINTS/ACTIVE/SIGN 常量与 SHA256 校验
│   ├── core/                    # 底层物理与执行器
│   │   ├── physics.py           # mjlab Simulation + MuJoCo Warp 子步限位、接触累积、旋翼 _Wrench
│   │   ├── actuators.py         # DM3507 髋 PD + M2006 轮速外特性 + 辨识/滤波/旋翼预留钩子
│   │   ├── kinematics.py        # 统一 wxyz 四元数、5 ms 编码器差分测速、五连杆闭链误差
│   │   ├── observations.py      # 32 维观测拼装、5 帧历史 FIFO、噪声注入
│   │   └── randomization.py     # 质量/惯量/CoM/摩擦/弹性(0..0.5)/增益/延迟(0..10 ms)/推扰
│   ├── state_machines/          # 模块化任务状态机钩子（后续接 jump / airborne / fly / single_wheel）
│   ├── tasks/                   # 任务配置（plane_cfg.py 等）
│   ├── env/                     # 向量化 BaseEnv、指令采样、直乘权重奖励（局部防爆限幅）、终止条件
│   ├── algo/                    # SafeRunningNormalizer、非对称 VelocityPPO、训练 Runner
│   ├── deploy/                  # ONNX 烘焙导出、Viser/MuJoCo 可视化、独立 CPU MuJoCo 回放
│   └── cli.py                   # 统一入口: propelleg-rl / python -m propelleg_rl
├── scripts/setup_linux.sh       # Linux CUDA 环境一键安装脚本
├── docs/
│   ├── INTERFACE_CONTRACT.md    # 32x5 观测/8 动作/坐标系/H723 固件对接契约
│   └── VALIDATION_CHECKLIST.md  # Linux GPU 验收清单与通过门槛
├── tests/                       # CPU 契约回归测试 + GPU 物理/烟雾训练测试
└── runs/                        # 本地运行日志与 checkpoint 输出目录（Git 仅保留 .gitkeep，产物自动忽略）
```

> **关于 `runs/` 目录**：仓内仅通过 `runs/.gitkeep` 保留空目录；每次训练会自动写入 `runs/<task>/<timestamp>/`（含 `model_*.pt`、`config.json`、`progress.json`、`latest.json` 及 TensorBoard `events.out.tfevents.*`），并被 `.gitignore` 忽略，**不会污染 Git 仓库**。

---

## 二、Linux GPU 环境配置（在训练机上执行）

推荐环境：Ubuntu 22.04/24.04 x86_64 + Python 3.11 + NVIDIA GPU（CUDA 13 驱动，已针对 RTX 5090 锁定 `requirements-linux-cuda.txt`）。

```bash
git clone <你的GitHub仓库URL> propelleg_mjlab
cd propelleg_mjlab
bash scripts/setup_linux.sh
source .venv/bin/activate
```

如果训练机已有 Conda Python 3.11 环境，也可指定基础解释器：

```bash
PROPELLEG_BASE_PYTHON=/path/to/python3.11 bash scripts/setup_linux.sh
```

---

## 三、常用命令

### 1. 快速检查 GPU 物理与观测契约
```bash
pytest tests/test_contracts.py
pytest -m gpu tests/test_mjlab_gpu.py
propelleg-rl check --task plane --num-envs 16 --steps 100
```

### 2. 启动第一版平地训练（`plane`）
默认配置：`8192` 并行环境、`integrator_dt=0.5 ms`、`motor_dt=5 ms`、`policy_dt=10 ms`、`vx ∈ [-2, 2] m/s`、`yaw ∈ [-2, 2] rad/s`、`height ∈ [0.09, 0.15] m`、初始 `pitch=0°`、`obs_normalization=True`（Actor `[128,64,32]` + Encoder `[128,64]→3`，Critic `[512,256,128]`）。

```bash
propelleg-rl train --task plane --max-iterations 10000
```

小规模调试或从断点恢复：
```bash
propelleg-rl train --task plane --num-envs 512 --iterations 20
propelleg-rl train --resume runs/plane/<timestamp>/model_1000.pt --iterations 2000
```

### 3. 查看 TensorBoard 曲线
```bash
tensorboard --logdir runs/plane --host 127.0.0.1 --port 6006
```

### 4. 可视化回放（支持 Viser 远程浏览器交互）
在 Linux 服务器启动 Viser（支持实时拖动 `vx / yaw / height` 滑块与 Reset）：
```bash
propelleg-rl play --checkpoint runs/plane/<timestamp>/model_9999.pt --num-envs 1 --steps 2000 --viewer viser --port 8080
```
如果通过 SSH 连接服务器，在本地电脑执行端口转发后即可用浏览器打开 `http://127.0.0.1:8080`：
```bash
ssh -L 8080:127.0.0.1:8080 <user>@<server_ip>
```
本地桌面也可直接用原生 MuJoCo 窗口回放：
```bash
propelleg-rl play --checkpoint runs/plane/<timestamp>/model_9999.pt --num-envs 1 --viewer mujoco
```

### 5. 导出自包含部署包 & 独立 CPU MuJoCo 闭环验证
```bash
propelleg-rl export \
  --checkpoint runs/plane/<timestamp>/model_9999.pt \
  --out runs/plane/<timestamp>/export_9999

propelleg-rl eval-mujoco \
  --bundle runs/plane/<timestamp>/export_9999 \
  --seconds 10 \
  --vx 0.5 --yaw 0.0 --height 0.12 \
  --viewer none
```

导出目录包含：
- `policy_fixed.onnx`（静态 `batch=1`，**已将 `obs_norm` 与 `history_norm` 均值/方差直接烘焙进计算图**）
- `policy_manifest.json`（完整网络契约、配置、电机参数、零位对齐与 SHA-256 校验）
- `policy_config.hpp` & `boot_check.hpp`（供 `Propelleg_deploy` 固件直接编译与开机黄金向量自检）

---

## 四、首次推送到 GitHub

本机尚未绑定远端 GitHub 仓库。请先在 GitHub 网页新建空仓库（例如 `Wuryyy/propelleg_mjlab`，不要勾选初始化 README），然后在本目录执行：

```bash
git remote add origin https://github.com/Wuryyy/propelleg_mjlab.git
git push -u origin main
```

---

## 五、设计文档

- [接口与部署契约 (`docs/INTERFACE_CONTRACT.md`)](docs/INTERFACE_CONTRACT.md)
- [Linux GPU 验收清单 (`docs/VALIDATION_CHECKLIST.md`)](docs/VALIDATION_CHECKLIST.md)
