# PropelLeg mjlab V1 接口与部署契约 (`propelleg_mjlab_32x5_v1`)

本文档固化第一版纯 `mjlab` 训练代码的坐标系、观测/动作维度、物理参数以及与 `Propelleg_deploy`（STM32H723）的对接细节。

---

## 1. 坐标系与四元数约定

- **四元数格式**：全仓库统一使用 **`wxyz`** (`[w, x, y, z]`)，与 MuJoCo 原生一致，禁止混用 `xyzw`。
- **`base_link` 装配旋转**：`assets/propelleg_v4/model.xml` 中机器人正立时 `base_link` 四元数为 `[0, 1, 0, 0]`（绕 X 轴旋转 180°）。
- **训练系变换 `SIGN = (1.0, -1.0, -1.0)`**：将 `base_link` 局部坐标向量（角速度、线速度、投影重力）转换到标准训练系（X 前、Y 左、Z 上）。正立静止时训练系投影重力为 `[0, 0, -1]`，直立度 `upright = -gravity[:, 2] = +1`。

---

## 2. 关节顺序与实机零位对齐

- **12 关节完整顺序 (`JOINTS`)**：
  `left_hip_a_joint`, `left_knee_a_joint`, `left_hip_b_joint`, `left_knee_b_joint`, `left_wheel_joint`, `left_propeller_joint`, `right_hip_a_joint`, `right_knee_a_joint`, `right_hip_b_joint`, `right_knee_b_joint`, `right_wheel_joint`, `right_propeller_joint`
- **6 个主动控制关节 (`ACTIVE`)**：
  `[0] left_hip_a` (左后髋), `[1] left_hip_b` (左前髋), `[2] left_wheel`, `[3] right_hip_a` (右后髋), `[4] right_hip_b` (右前髋), `[5] right_wheel`
- **实机零位对齐**：沿用 `assets/propelleg_v4/deployment_motor_zero_v40.json`，`q_model = s * q_hw + offset`，四髋（左后、左前、右后、右前）`offset = [-0.4091875358, +0.0160324282, -0.4091875358, +0.0160324282] rad`。

---

## 3. 32×5 Actor 观测空间 (`OBS_DIM = 32`, `HISTORY_FRAMES = 5`)

每帧 **32 维**，历史拼接 **5 帧 = 160 维**（时间由旧到新排列，索引 `[-32:]` 为最新帧），所有分量最终裁剪到 `[-100.0, 100.0]`：

| 索引 | 名称 | 维度 | 内容与单位 | 缩放系数 | 噪声幅值（均匀分布） |
|---|---|---:|---|---|---|
| `0:3` | `base_ang_vel` | 3 | 训练系机体角速度 (rad/s) | `× 0.25` | `±(0.2 × 0.25)` |
| `3:6` | `projected_gravity` | 3 | 训练系单位重力向量 | `× 1.0` | `±0.05` |
| `6:9` | `commands` | 3 | `[vx (m/s), yaw (rad/s), height (m)]` | `× [2.0, 0.25, 5.0]` | `0` |
| `9:12` | `jump_commands` | 3 | 预留跳跃指令 `[jump_flag, jump_phase, target_jump_h]`（`plane` 恒为 `0`） | `× 1.0` | `0` |
| `12:16` | `hip_pos_rel` | 4 | 四髋相对默认角 `q[HIPS] - default_q[HIPS]` (rad) | `× 1.0` | `±0.02` |
| `16:22` | `joint_vel` | 6 | 5 ms 编码器差分测速（ACTIVE 顺序，rad/s） | `× 0.05` | `±(1.5 × 0.05)` |
| `22:30` | `prev_action` | 8 | 上一拍裁剪后的 8 维动作（旋翼关闭时 `[6:8]=0`） | `× 1.0` | `0` |
| `30:32` | `rotor_omega_norm` | 2 | 左右旋翼转速 `omega / omega_max`（旋翼关闭时为 `0`） | `× 1.0` | `0` |

### `SafeRunningNormalizer` 说明
- 训练时开启 `obs_normalization=True`，同时在导出 `policy_fixed.onnx` 时把均值和方差直接烘焙进计算图，**固件端无需维护归一化参数**。
- 对于方差 `< 1e-8` 的恒定零通道（例如 `plane` 训练阶段的 `jump_commands [9:12]` 与 `rotor_omega_norm [30:32]`），归一化器自动保持 `mean = 0.0, std = 1.0`，避免除以 `eps` 引起数值放大或破坏后续续训。

---

## 4. 8 维动作空间与控制律 (`ACTION_DIM = 8`)

策略以 **100 Hz** (`policy_dt = 10 ms`) 输出 8 维动作 `a[0:8]`；底层电机控制以 **200 Hz** (`motor_dt = 5 ms`) 执行（内部 `0.5 ms × 10` 积分子步）：

- **四髋 (`i ∈ {0, 1, 3, 4}`)**：
  - `q_target = clamp(default_q[i] + position_scale * a[i], lower_q[i], upper_q[i])`（当前 `position_scale = 0.5 rad`）
  - `tau_req = hip_kp * (q_target - q[i]) - hip_kd * qd[i]`（当前 `hip_kp = 8.0`, `hip_kd = 0.1`，峰值 `3.0 N·m` / 5 s 后连续 `0.8 N·m`）
- **两轮 (`i ∈ {2, 5}`)**：
  - `v_target = velocity_scale * a[i]`（当前 `velocity_scale = 10.0 rad/s`）
  - `tau_req = wheel_kd * (v_target - qd[i])`（当前 `wheel_kd = 0.15`，上限 `±1.0 N·m` 并施加 M2006 416～500 rpm 线性外特性限制）
- **两旋翼 (`i ∈ {6, 7}`)**：
  - `plane` 任务通过 `ActionDistribution` 掩码恒置 `0.0`；开启 `rotors_enabled=True` 时映射为 `[0, 1]` 推力/转速指令。

---

## 5. 与 `Propelleg_deploy` 固件的对齐改动点

当前 `Propelleg_deploy` 使用 29×5 契约。若将本仓库训练出的 32×5 模型部署到 STM32H723，固件端只需做两处小改动：
1. 在 `core.hpp` 中把 `ObsSize` 设为 `32`（`HistorySize = 160`）。
2. 在 `core.cpp` 的 `observation()` 中，于 `o[6..8]`（`commands`）之后插入 `o[9..11] = 0.0f`（或接遥控跳跃指令），并将原 `o[9..28]` 整体后移 3 位到 `o[12..31]`。
3. 使用 `propelleg-rl export` 自动产出的 `policy_fixed.onnx`、`policy_config.hpp` 与 `boot_check.hpp` 送入 STM32Cube.AI 10.2.0 生成 C 网络。

---

## 6. 预留扩展钩子（第一版全部默认关闭）

在 `core/actuators.py` 中已内置三个开关，后续扩展无需改动核心架构：
- `enable_sysid_model: bool = False` → 设为 `True` 即启用实测延迟队列（`hip_queue` / `wheel_queue`）与一阶时间常数响应（`tau_s` / `wheel_tau_s`）。
- `velocity_lpf_alpha: float = 1.0` → 设为 `< 1.0`（例如 `0.5`）即启用与实机一致的离散一阶 EMA 速度低通滤波。
- `rotors_enabled: bool = False` → 设为 `True` 即启用后大腿固连 F90 旋翼动力学与 MuJoCo Warp 世界系推力/反扭矩注入。
