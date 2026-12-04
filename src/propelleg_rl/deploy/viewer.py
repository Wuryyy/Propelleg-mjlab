"""Unified viewer supporting Viser (browser), native MuJoCo passive viewer, or headless."""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np


class RolloutViewer:
    """Thin abstraction over `viser`, `mujoco`, and headless (`none`) backends."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        *,
        mode: str = "viser",
        port: int = 8080,
        default_vx: float = 0.0,
        default_yaw: float = 0.0,
        default_height: float = 0.12,
        on_reset: Callable[[], None] | None = None,
    ) -> None:
        if mode not in ("viser", "mujoco", "none"):
            raise ValueError(f"Unsupported viewer mode: {mode!r}")
        self.mode = mode
        self.mj_model = mj_model
        self.mj_data = mujoco.MjData(mj_model)
        self._viewer = None
        self._viser_server = None
        self._viser_scene = None
        self._vx = float(default_vx)
        self._yaw = float(default_yaw)
        self._height = float(default_height)
        self._reset_requested = False
        self._on_reset = on_reset

        if mode == "mujoco":
            from mujoco import viewer as mj_viewer

            self._viewer = mj_viewer.launch_passive(mj_model, self.mj_data)
            self._viewer.cam.distance = 0.7
        elif mode == "viser":
            import viser
            from mjviser import ViserMujocoScene

            self._viser_server = viser.ViserServer(host="0.0.0.0", port=port)
            self._viser_scene = ViserMujocoScene(self._viser_server, mj_model, num_envs=1)
            with self._viser_server.gui.add_folder("Commands"):
                vx_slider = self._viser_server.gui.add_slider(
                    "vx (m/s)", min=-1.5, max=1.5, step=0.05, initial_value=self._vx
                )
                yaw_slider = self._viser_server.gui.add_slider(
                    "yaw (rad/s)", min=-2.0, max=2.0, step=0.05, initial_value=self._yaw
                )
                h_slider = self._viser_server.gui.add_slider(
                    "height (m)", min=0.09, max=0.15, step=0.002, initial_value=self._height
                )
                reset_btn = self._viser_server.gui.add_button("Reset Robot")

            @vx_slider.on_update
            def _(_event) -> None:
                self._vx = float(vx_slider.value)

            @yaw_slider.on_update
            def _(_event) -> None:
                self._yaw = float(yaw_slider.value)

            @h_slider.on_update
            def _(_event) -> None:
                self._height = float(h_slider.value)

            @reset_btn.on_click
            def _(_event) -> None:
                self._reset_requested = True

            print(f"Viser viewer listening on http://127.0.0.1:{port}", flush=True)

    def is_running(self) -> bool:
        if self.mode == "mujoco" and self._viewer is not None:
            return bool(self._viewer.is_running())
        return True

    def command_values(self) -> tuple[float, float, float]:
        return self._vx, self._yaw, self._height

    def consume_reset(self) -> bool:
        requested = self._reset_requested
        self._reset_requested = False
        if requested and self._on_reset is not None:
            self._on_reset()
        return requested

    def sync(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        if self.mode == "none":
            return
        self.mj_data.qpos[:] = qpos
        self.mj_data.qvel[:] = qvel
        mujoco.mj_forward(self.mj_model, self.mj_data)
        if self.mode == "mujoco" and self._viewer is not None:
            self._viewer.cam.lookat[:] = self.mj_data.qpos[:3]
            self._viewer.sync()
        elif self.mode == "viser" and self._viser_scene is not None:
            self._viser_scene.update_from_mjdata(self.mj_data)

    def close(self) -> None:
        if self.mode == "mujoco" and self._viewer is not None:
            self._viewer.close()
        elif self.mode == "viser" and self._viser_server is not None:
            self._viser_server.stop()
