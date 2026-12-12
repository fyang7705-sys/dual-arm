"""RoboDojo stack-blocks scenes, served together to the online learner.

Run this inside the simulator image, after the Isaac app has started. The
learner connects over TCP from the host conda environment. ``--num-envs``
scenes share one physics step.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Serve stack-blocks envs to the online learner.")
parser.add_argument("--task", required=True)
parser.add_argument("--env-cfg", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--once", action="store_true")
parser.add_argument("--layout-source", choices=("random", "eval", "train", "validation"), default="random")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--domain-randomization", action="store_true")
parser.add_argument("--expert-output", help="Run v04 once and save a successful HDF5 demonstration")
parser.add_argument("--handoff-request", help="Record a checkpoint preview or replay a marked expert handoff")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if (args.expert_output or args.handoff_request) and (
    args.num_envs != 1 or args.task not in ("stack_blocks", "stack_blocks_random")
):
    parser.error("Expert collection requires one stack_blocks or stack_blocks_random scene")
if args.expert_output and args.handoff_request:
    parser.error("Select either --expert-output or --handoff-request")
if args.handoff_request and args.layout_source != "eval":
    parser.error("--handoff-request requires --layout-source eval")

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from omegaconf import OmegaConf

from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
from utils.load_file import load_yaml
from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs


def main() -> None:
    repo = os.environ.get("STACK_BLOCKS_ROOT", "/stack-blocks")
    src = os.path.join(repo, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from starter.envs.isaac_batch import bind_eval_layouts, install_parallel_control
    from starter.envs.remote import serve
    from starter.envs.stack_blocks import ParallelAdapter

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    task_name, task_class = task_registry.load_task_class(args.task)
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, args.env_cfg + ".yml"))
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task_name)),
        }
    )
    requested = int(args.num_envs)
    if requested < 1:
        raise SystemExit("num_envs must be positive")
    width = resolve_random_task_num_envs(task_name, requested, env_cfg.sim)
    if width != requested:
        raise SystemExit(
            f"num_envs {requested} is above the limit {width} for {task_name}. "
            "Lower num_envs in the training config."
        )
    OmegaConf.update(env_cfg, "sim.scene.num_envs", width, force_add=True)
    # process_randomization reads eval_cfg. The online server is not an eval client,
    # so domain randomization stays off unless that block is filled in later.
    randomization = {key: bool(args.domain_randomization) for key in
                     ("random_table", "random_ground", "random_background")}
    OmegaConf.update(env_cfg, "eval_cfg", {"domain_randomization": randomization}, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _eval_num = process_config(env_cfg, task_name=task_name)
    observation = eval_cfg.get("observation") or {}
    if args.expert_output or args.handoff_request:
        from starter.experts.v04 import CAMERAS, V04Expert

        vision = {**observation.get("vision", {}), "depth": True,
                  "intrinsic_matrix": True, "extrinsic_matrix": True}
        observation = {**observation, "vision": vision}
        for camera in CAMERAS:
            config_path = f"camera.annotator.{camera}"
            OmegaConf.update(env_cfg, f"{config_path}.enabled", True, force_add=True)
            OmegaConf.update(env_cfg, f"{config_path}.distance_to_image_plane_capture",
                             {"type": "distance_to_image_plane", "device": "cpu"}, force_add=True)
    else:
        # Keep only the permitted head-camera capture for online learning.
        for camera in ("cam_left_wrist", "cam_right_wrist"):
            OmegaConf.update(env_cfg, f"camera.annotator.{camera}.enabled", False, force_add=True)
    OmegaConf.update(env_cfg, "sim.scene.num_envs", width, force_add=True)
    # Official eval sets this from observation.collect_freq. Without it,
    # CameraManager treats default_frequency as a local and crashes while
    # creating the wrist and head cameras.
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        observation.get("collect_freq", 0),
        force_add=True,
    )
    env_cfg.sim.seed = [args.seed + index for index in range(width)]
    OmegaConf.update(env_cfg, "sim.device", args.device, force_add=True)
    task = task_class(env_cfg, simulation_app)
    install_parallel_control(task, observation, task_name)
    layouts = args.layout_source
    if args.layout_source != "random":
        split = None if args.layout_source == "eval" else args.layout_source
        layout_count = bind_eval_layouts(task, task_name, args.env_cfg, seed=args.seed, split=split)
        layouts = f"{args.layout_source} ({layout_count})"
    print(f"[env] task {task_name} ready num_envs {width} layouts={layouts}", flush=True)
    try:
        adapter = ParallelAdapter(task, capture_raw=bool(args.handoff_request))
        if args.handoff_request:
            from starter.handoffs import run_request

            run_request(adapter, args.handoff_request, layout_count)
            return
        if args.expert_output:
            adapter.reset_batch([args.seed])
            report = V04Expert(task).run(output=args.expert_output, seed=args.seed)
            print(json.dumps(report, ensure_ascii=False), flush=True)
            if "output" not in report:
                raise SystemExit("v04 did not produce a successful demonstration")
            return
        serve(adapter, args.host, args.port, once=args.once)
    except BaseException:
        # Isaac can exit from framework shutdown before Python prints the error.
        traceback.print_exc()
        raise
    finally:
        task.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
