# Linux GPU 环境验收清单 (`VALIDATION_CHECKLIST`)

在配备 NVIDIA GPU（如 RTX 5090）的 Linux 训练机完成部署后，请按本清单逐项验证第一版代码。

---

## 阶段 A：基础安装与 CPU 契约回归测试

1. **安装环境并验证 PyTorch + Warp CUDA 互通**：
   ```bash
   bash scripts/setup_linux.sh
   source .venv/bin/activate
   ```
   **通过标准**：打印 `Propelleg mjlab CUDA ready: <GPU型号>`，无报错。

2. **运行纯 CPU 契约单元测试**：
   ```bash
   pytest -v tests/test_contracts.py
   ```
   **通过标准**：全部用例 PASS，覆盖：
   - V4 资产文件与 `model.xml` / `515` 个 STL 完整性检查
   - 32×5 观测拼接、缩放与历史滑动队列
   - `SafeRunningNormalizer` 对零方差通道（`[9:12]`, `[30:32]`）保持 `std=1.0`
   - `PropellegActuators` 3 个预留钩子（`enable_sysid_model`, `velocity_lpf_alpha`, `rotors_enabled`）与 M2006 外特性
   - 直乘权重奖励公式精度与局部防爆限幅
   - `ExportPolicy` ONNX 导出与 PyTorch/ORT 误差 `< 1e-5`

---

## 阶段 B：GPU 物理与烟雾训练测试

3. **运行 GPU 物理回归测试**：
   ```bash
   pytest -v -m gpu tests/test_mjlab_gpu.py
   ```
   **通过标准**：全部用例 PASS，覆盖：
   - 0.5 ms 子步下五连杆闭链误差 `< 0.1 mm`（`1e-4 m`）
   - 部分环境重置（Partial Reset）不会污染其他并行环境的历史帧、差分测速和观测
   - 子步地面接触力累积与倾倒终止逻辑正常
   - `2` 轮迷你 PPO 训练（含断点保存与 `--resume` 恢复）完整跑通且所有 loss 有限

4. **8192 并行环境正式吞吐与收敛测试**：
   ```bash
   propelleg-rl train --task plane --num-envs 8192 --iterations 200
   ```
   **通过标准**：
   - 无 NaN/Inf 或闭链发散报错，输出 `runs/plane/<timestamp>/model_200.pt`
   - 在 TensorBoard 中可正常看到 `Train/reward_per_step`、`Loss/*`、`Episode/reward/*`、`Episode/termination/*`

---

## 阶段 C：完整训练、Viser 可视化与跨引擎导出验证

5. **完整平地策略训练**（建议 3000～10000 轮）：
   ```bash
   propelleg-rl train --task plane --max-iterations 10000
   ```
   **观察指标**：
   - `Episode/termination/tilt` 与 `selected_contact` 随训练趋近 `0`
   - `Loss/velocity_estimation` 稳定下降
   - `Episode/reward/tracking_lin_vel` 与 `tracking_ang_vel` 稳定上升

6. **Viser 交互式回放验收**：
   ```bash
   propelleg-rl play --checkpoint runs/plane/<timestamp>/model_9999.pt --num-envs 1 --steps 3000 --viewer viser --port 8080
   ```
   **通过标准**：在浏览器滑块调节 `vx ∈ [-2, 2] m/s`、`yaw ∈ [-2, 2] rad/s`、`height ∈ [0.09, 0.15] m` 时机身平稳跟随，无剧烈抖动或跌倒。

7. **导出部署包与独立 CPU MuJoCo 闭环验证**：
   ```bash
   propelleg-rl export \
     --checkpoint runs/plane/<timestamp>/model_9999.pt \
     --out runs/plane/<timestamp>/export_9999

   propelleg-rl eval-mujoco \
     --bundle runs/plane/<timestamp>/export_9999 \
     --seconds 5.0 \
     --vx 0.0 --yaw 0.0 --height 0.12 \
     --viewer none
   ```
   **通过标准**：
   - `export` 打印无报错，生成 `policy_fixed.onnx`、`policy_manifest.json`、`policy_config.hpp`、`boot_check.hpp`
   - `policy_manifest.json` 中 `onnx_max_parity_error < 1e-5`
   - `eval-mujoco` 返回 `"terminations": 0` 且 `"max_closure_m" < 0.001`（闭链误差 `< 1 mm`）
