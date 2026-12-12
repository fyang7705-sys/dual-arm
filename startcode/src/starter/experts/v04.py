"""Run the vendored v04 stack-blocks expert in an initialized RoboDojo scene."""

from __future__ import annotations

import math
import os
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from starter.interfaces import ARM_KEYS, BLOCK_LABELS, STEP_LIMIT
from starter.paths import REPO_ROOT

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
SIDES = {"primary": "left", "secondary": "right"}


class Pose(NamedTuple):
    position: tuple
    quaternion_wxyz: tuple
    frame: str


def _rotation(quat):
    return Rotation.from_quat(np.roll(quat, -1))


def _transform(pose):
    result = np.eye(4)
    result[:3, :3] = _rotation(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def _pose(transform):
    quat = np.roll(Rotation.from_matrix(transform[:3, :3]).as_quat(), 1)
    return np.r_[transform[:3, 3], quat]


def _numpy(value):
    return np.asarray(value.detach().cpu() if hasattr(value, "detach") else value)


def _world_points(view):
    depth = np.asarray(view["depth"])
    row, col = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[row, col]
    k = view["intrinsic_matrix"]
    # USD cameras look along negative Z, with image rows pointing down.
    points = np.column_stack(((col - k[0, 2]) * z / k[0, 0],
                              -(row - k[1, 2]) * z / k[1, 1], -z))
    transform = view["extrinsic_matrix"]
    return points @ transform[:3, :3].T + transform[:3, 3]


def _append_frame(episode, raw, action, frame):
    fields = {f"vision/{camera}/colors": np.asarray(raw["vision"][camera]["color"], dtype=np.uint8)
              for camera in CAMERAS}
    for group, source in (("state", raw["state"]), ("action", action)):
        fields.update({f"{group}/{key}": np.asarray(source[key], dtype=np.float32) for key in ARM_KEYS})
    for key, value in fields.items():
        if frame == 0:
            episode.create_dataset(
                key, shape=(0, *value.shape), maxshape=(None, *value.shape),
                chunks=(1, *value.shape), dtype=value.dtype,
                compression="lzf" if key.startswith("vision/") else None,
            )
        column = episode[key]
        column.resize(frame + 1, axis=0)
        column[frame] = value


class V04Expert:
    """Capture home at reset, then run v04 once on the current scene state.

    The task must have parallel control installed and all three RGB-D cameras
    enabled. To hand over after learner actions, pass their count to run().
    """

    def __init__(self, task):
        if task.num_envs != 1:
            raise ValueError("v04 expert requires one RoboDojo scene")
        self.task = task
        self.manager = task.robot_manager
        by_name = {robot.arm_name: robot for robot in self.manager.robot_list if robot.type == "target"}
        self.robots = {arm: by_name[f"{side}_arm"] for arm, side in SIDES.items()}
        self.articulations = {
            arm: self.manager.robot_key[self.manager.robot_list.index(robot)]
            for arm, robot in self.robots.items()
        }
        self.world_from_arm = {
            arm: _transform(self.manager.get_link_pose(robot, robot.base_link, env_idx_list=[0], is_relative=True)[0])
            for arm, robot in self.robots.items()
        }
        self.world_from_base = _transform(self.robots["primary"].entity_origin_pose)
        self.base_from_world = np.linalg.inv(self.world_from_base)
        self.tcp_offsets = {arm: np.array([robot.gripper_bias, 0, 0]) for arm, robot in self.robots.items()}
        self.interval = max(1, int(task.online_obs.collect_interval))
        self.limit = int(getattr(task, "step_lim", STEP_LIMIT))
        self.home = self.get_robot_state()
        self.block_bounds = self._block_bounds_at_reset()
        self.raw = None
        self.segments = {}
        self.steps = 0
        self.success = self.terminated = self.truncated = False
        self.episode = None
        self.record_start = 0

    def _joints(self, arm):
        return self.manager.get_joint(self.robots[arm], env_idx_list=[0])[0]

    def _gripper_limits(self, arm):
        index = self.robots[arm].gripper_joint_indices[0]
        return _numpy(self.articulations[arm].data.joint_pos_limits[0, index])

    def _opening(self, arm):
        robot = self.robots[arm]
        low, high = self._gripper_limits(arm)
        position = self.manager.get_end_effector_real_val(robot, env_idx_list=[0])[0][0]
        fraction = (position - low) / (high - low)
        return float(np.clip(fraction if robot.gripper_move["sign"] == 1 else 1 - fraction, 0, 1))

    def _tcp_pose(self, arm):
        link = self.manager.get_real_endpose(self.robots[arm], env_idx_list=[0])[0]
        base_from_tcp = self.base_from_world @ _transform(link)
        base_from_tcp[:3, 3] += base_from_tcp[:3, :3] @ self.tcp_offsets[arm]
        tcp = _pose(base_from_tcp)
        return Pose(tuple(tcp[:3]), tuple(tcp[3:]), "primary_base")

    def get_robot_state(self):
        return SimpleNamespace(
            base_frame="primary_base",
            joint_positions={arm: self._joints(arm) for arm in self.robots},
            end_effector_poses={arm: self._tcp_pose(arm) for arm in self.robots},
            gripper_positions={arm: self._opening(arm) for arm in self.robots},
        )

    def _observation(self):
        if self.raw is None:
            self.raw = self.task.get_obs_batch([0])[0]
        return self.raw

    def get_task_context(self):
        return SimpleNamespace(
            language=self._observation()["instruction"],
            metadata={"episode_steps_remaining": max(0, self.limit - self.steps)},
        )

    def _block_bounds_at_reset(self):
        # The USD mesh and rigid-body pose share the reset pose. After motion,
        # the USD mesh can stay at that pose while PhysX reports the live pose.
        layout = self.task.scene_manager.layout_manager
        bounds = {}
        for label in BLOCK_LABELS:
            name = layout.get_instance_name(0, label)
            if name is None:
                continue
            world_vertices = layout.get_scene_object(0, name).sample_mesh_vertices()[0]
            if not world_vertices.size:
                continue
            pos, quat = layout.get_instance_pose(0, inst_name=name, relative=False)
            vertices = _rotation(_numpy(quat)).inv().apply(world_vertices - _numpy(pos))
            bounds[label] = (name, (vertices.min(axis=0), vertices.max(axis=0)))
        return bounds

    def _block_geometry(self):
        layout = self.task.scene_manager.layout_manager
        for label, (name, bounds) in self.block_bounds.items():
            pos, quat = layout.get_instance_pose(0, inst_name=name, relative=False)
            yield label, _numpy(pos), _rotation(_numpy(quat)).as_matrix(), bounds

    def get_simulator_blocks(self):
        """Return a block for each scene instance, including occluded surfaces."""
        base_rotation = self.base_from_world[:3, :3]
        base_offset = self.base_from_world[:3, 3]
        blocks = []
        for label, pos, world_rotation, (low, high) in self._block_geometry():
            rotation = base_rotation @ world_rotation
            center = rotation @ ((low + high) / 2) + base_rotation @ pos + base_offset
            half_height = np.abs(rotation[2]) @ ((high - low) / 2)
            horizontal_axis = np.argmin(np.abs(rotation[2]))
            yaw = math.atan2(rotation[1, horizontal_axis], rotation[0, horizontal_axis]) % (math.pi / 2)
            blocks.append({
                "label": label, "x": float(center[0]), "y": float(center[1]),
                "ztop": float(center[2] + half_height), "zlow": float(center[2] - half_height),
                "yaw": yaw, "score": 1.0,
            })
        return blocks

    def segment_text(self, camera, prompt):
        if camera not in self.segments:
            points = _world_points(self._observation()["vision"][camera])
            candidates = []
            for label, pos, rotation, (low, high) in self._block_geometry():
                local = (points - pos) @ rotation
                selected = points[np.all((local >= low - .0015) & (local <= high + .0015), axis=1)]
                if len(selected) > 4800:
                    selected = selected[np.linspace(0, len(selected) - 1, 4800, dtype=int)]
                if len(selected):
                    selected = selected @ self.base_from_world[:3, :3].T + self.base_from_world[:3, 3]
                    candidates.append(SimpleNamespace(label=label, score=1.0, points=selected))
            self.segments[camera] = SimpleNamespace(ok=True, segmentations=candidates)
        return self.segments[camera]

    def _link_target(self, pose, arm):
        world_from_link = self.world_from_base @ _transform((*pose.position, *pose.quaternion_wxyz))
        world_from_link[:3, 3] -= world_from_link[:3, :3] @ self.tcp_offsets[arm]
        return _pose(world_from_link).tolist()

    def solve_ik(self, pose, *, arm, backend):
        result = self.manager.solve_ik(target_pose=self._link_target(pose, arm), env_idx=0, robot=self.robots[arm])
        ok = result["status"] == "Success"
        return SimpleNamespace(ok=ok, joints=result.get("joint_value"), error=None if ok else result["status"])

    def _action_pose(self, arm, joints, reference):
        solver = self.manager.ik_solver[self.robots[arm].robot_name]
        state = solver._build_joint_state(joints)
        tool = solver.motion_planner.compute_kinematics(state).tool_poses.to_dict()[solver.ee_link]
        pos = _numpy(tool.position).reshape(3) - solver.frame_bias
        quat = _numpy(tool.quaternion).reshape(4)
        result = _pose(self.world_from_arm[arm] @ _transform(np.r_[pos, quat]))
        if np.dot(result[3:], reference[3:]) < 0:
            result[3:] *= -1
        return result

    def _advance(self, arm, *, joints=None, opening=None):
        robot = self.robots[arm]
        arm_key = self.manager.process_name(robot.arm_name)
        gripper_key = self.manager.process_name(robot.gripper_name)
        low, high = robot.gripper_scale
        sign = robot.gripper_move["sign"]
        queue = self.manager.control_manager
        control = {}
        if joints is not None:
            control[arm_key] = {"position": joints.tolist()}
        if opening is not None:
            if opening == 0:
                position = low if sign == 1 else high
            else:
                position = float(np.clip(self._gripper_limits(arm)[1 if sign == 1 else 0], low, high))
            mimic = robot.gripper_move["mimic"]
            control[gripper_key] = {"position": [position, position * mimic[1] + mimic[2]]}
        if self.episode is not None:
            raw = self._observation()
            targets = queue.prev_control[0] | control
            action = {}
            for name, other in self.robots.items():
                side = SIDES[name]
                pose_key = f"{side}_ee_pose"
                target = targets[self.manager.process_name(other.arm_name)]["position"]
                action[pose_key] = self._action_pose(name, target, raw["state"][pose_key])
                key = self.manager.process_name(other.gripper_name)
                lower, upper = other.gripper_scale
                value = targets[key]["position"][0]
                fraction = (value - lower) / (upper - lower)
                normalized = fraction if other.gripper_move["sign"] == 1 else 1 - fraction
                action[key] = [float(np.clip(normalized, 0, 1))]
            _append_frame(self.episode, raw, action, self.steps - self.record_start)

        queue.push([0], [[control] * self.interval])
        for _ in range(self.interval):
            self.manager.control_robot(meta_control_list=queue.pop([0]))
            self.task.sim_step(render=False)
        self.steps += 1
        self.raw = None
        self.segments.clear()
        reward = self.task.reward_manager
        reward.step(env_idx_list=[0])
        self.success = float(reward.get_reward(final_check=self.steps >= self.limit)[0]) >= 1.0 - 1e-3
        self.terminated = self.success or not self.task.success[0]
        self.truncated = self.steps >= self.limit and not self.terminated

    def _result(self, start, ok, error=None):
        return SimpleNamespace(
            ok=ok, steps_executed=self.steps - start,
            error=SimpleNamespace(message=error) if error else None,
            terminated=self.terminated, truncated=self.truncated,
        )

    def move_to_joints(self, joints, *, tolerance, max_steps, arm):
        start = self.steps
        target = np.asarray(joints)
        current = self._joints(arm)
        # Keep the same conservative per-tick joint interpolation as v04.
        robot = self.robots[arm]
        bounds = _numpy(self.articulations[arm].data.soft_joint_pos_limits[0, robot.arm_joint_indices])
        travel = target - current
        directional = np.where(travel >= 0, bounds[:, 1], -bounds[:, 0])
        caps = np.minimum(directional * self.task.dt * self.interval, .05)
        if np.any(caps <= 0) or not np.all(np.isfinite(caps)):
            caps = .05
        waypoints = max(1, math.ceil(np.max(np.abs(travel) / caps)))
        if waypoints > max_steps:
            return self._result(start, False, "planned trajectory exceeds max_steps")
        while self.steps - start < max_steps and not (self.terminated or self.truncated):
            fraction = min(1.0, (self.steps - start + 1) / waypoints)
            self._advance(arm, joints=current + fraction * travel)
            if fraction == 1 and np.max(np.abs(target - self._joints(arm))) <= tolerance:
                return self._result(start, True)
        return self._result(start, self.success, None if self.success else "joint target not reached")

    def move_to_pose(self, pose, *, tolerance, max_steps, arm, strategy):
        ik = self.solve_ik(pose, arm=arm, backend=strategy.ik_solver)
        if not ik.ok:
            return self._result(self.steps, False, ik.error)
        result = self.move_to_joints(ik.joints, tolerance=.01, max_steps=max_steps, arm=arm)
        actual = self._tcp_pose(arm)
        position_error = np.linalg.norm(np.subtract(pose.position, actual.position))
        angular_error = (_rotation(pose.quaternion_wxyz).inv() * _rotation(actual.quaternion_wxyz)).magnitude()
        if result.ok and not self.success and (position_error > tolerance or angular_error > math.radians(10)):
            result.ok = False
            result.error = SimpleNamespace(message="final pose outside target tolerance")
        return result

    def _set_gripper(self, arm, target):
        start = self.steps
        recent = []
        while self.steps - start < 30 and not (self.terminated or self.truncated):
            self._advance(arm, opening=target)
            actual = self._opening(arm)
            recent.append(actual)
            if abs(actual - target) <= .05 or (target == 0 and len(recent) >= 5 and np.ptp(recent[-5:]) <= .005):
                return self._result(start, True)
        return self._result(start, self.success, None if self.success else "gripper target not reached")

    def _reset_arms(self):
        calls = []

        def record(name, arm, result):
            call = {"name": f"{name}:{arm}", "ok": result.ok, "steps": result.steps_executed}
            if result.error:
                call["error"] = result.error.message
            calls.append(call)
            return result.ok and not (result.terminated or result.truncated)

        gripper_target = 1.0
        tolerance = .01
        for arm in self.robots:
            if self._opening(arm) < gripper_target - .05:
                if not record("handoff_open", arm, self._set_gripper(arm, gripper_target)):
                    return calls, False
        for arm in self.robots:
            target = self.home.joint_positions[arm]
            if np.max(np.abs(np.asarray(target) - self._joints(arm))) > tolerance:
                result = self.move_to_joints(target, tolerance=tolerance, max_steps=150, arm=arm)
                if not record("handoff_home", arm, result):
                    return calls, False
        return calls, True

    def _run_policy(self):
        # v04 reads its reset home once, then reads the live state for all further calls.
        def states():
            yield self.home
            while True:
                yield self.get_robot_state()

        state = states()
        api = {
            "get_robot_state": state.__next__,
            "get_task_context": self.get_task_context,
            "Pose": Pose,
            "MotionStrategy": SimpleNamespace,
            "segment_text": self.segment_text,
            "get_simulator_blocks": self.get_simulator_blocks,
            "preserve_existing_stack": self.preserve_stack,
            "mask_to_point_cloud": lambda candidate, camera, target_frame: candidate,
            "solve_ik": self.solve_ik,
            "move_to_pose": self.move_to_pose,
            "move_to_joints": self.move_to_joints,
            "open_gripper": lambda *, arm: self._set_gripper(arm, 1),
            "close_gripper": lambda *, arm: self._set_gripper(arm, 0),
        }
        return runpy.run_path(str(REPO_ROOT / "v04_inhand_rect.py"), init_globals=api)["result"]

    def _run(self, *, reset_arms=False):
        calls, ready = self._reset_arms() if reset_arms else ([], True)
        reset_steps = self.steps - self.start_step
        if ready:
            report = self._run_policy()
        else:
            report = {"calls": [], "plan": "none"}
            if not self.success:
                report["error"] = "Arm reset ended before the expert could start planning"
        if reset_arms:
            report.update(calls=calls + report["calls"], arm_reset_steps=reset_steps,
                          steps_used=self.steps - self.start_step)
        reward = self.task.reward_manager
        signals = reward.get_reward(final_check=True)
        report.update(success=float(signals[0]) >= 1.0 - 1e-3,
                      score=float(reward.get_score(reward_lst=signals)[0]),
                      control_steps=self.steps - self.start_step,
                      physics_steps=(self.steps - self.start_step) * self.interval)
        return report

    def run(self, *, output=None, seed=None, steps_before=0, reset_arms=False,
            preserve_stack=True, save_prefix=None, save_video=None):
        """Run on the live scene and optionally save a demo and review video."""
        if not 0 <= steps_before < self.limit:
            raise ValueError("steps_before must be inside the task step budget")
        self.start_step = self.steps = steps_before
        self.preserve_stack = preserve_stack
        if output is None:
            return self._run(reset_arms=reset_arms)

        import h5py

        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent) as temporary:
            with h5py.File(temporary.name, "w") as episode:
                self.episode = episode
                try:
                    self.record_start = steps_before if save_prefix is None else 0
                    episode.attrs.update(expert="v04_inhand_rect", start_step=steps_before,
                                         expert_start_frame=steps_before - self.record_start,
                                         frequency=1 / (self.task.dt * self.interval))
                    if seed is not None:
                        episode.attrs["episode_seed"] = seed
                    if save_prefix is not None:
                        save_prefix(episode)
                    report = self._run(reset_arms=reset_arms)
                    if reset_arms:
                        episode.attrs["arm_reset_steps"] = report["arm_reset_steps"]
                finally:
                    self.episode = None
            if report["success"] and report["control_steps"]:
                os.link(temporary.name, path)
                report["output"] = str(path)
                if save_prefix is not None:
                    report["training_frames"] = self.steps
            if save_video is not None:
                final_vision = self._observation()["vision"]
                with h5py.File(temporary.name, "r") as recording:
                    report.update(save_video(recording, final_vision))
        return report
