"""Record and replay checkpoint actions for manual RoboDojo interventions."""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

from starter.experts.v04 import CAMERAS, V04Expert, _append_frame
from starter.interfaces import ARM_KEYS, BLOCK_LABELS, unpack_ee_action


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def replay_state(adapter):
    raw = adapter.raw_observations[0]
    robot = np.concatenate([raw["state"][key] for key in ARM_KEYS])
    blocks = adapter.privileged_batch([0])[0]["blocks"]
    objects = np.concatenate([np.r_[blocks[label]["pos"], blocks[label]["rot"]] for label in BLOCK_LABELS])
    return np.r_[robot, objects].astype(np.float32)


def matched_state(expected, actual):
    # Position in metres, normalized gripper opening, and unit-quaternion angle.
    positions = [0, 1, 2, 8, 9, 10, 16, 17, 18, 23, 24, 25, 30, 31, 32]
    quaternions = [3, 11, 19, 26, 33]
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(expected)):
        return False
    for start in quaternions:
        a, b = expected[start:start + 4], actual[start:start + 4]
        cosine = abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        if not cosine >= np.cos(np.deg2rad(5) / 2):
            return False
    return (np.allclose(expected[positions], actual[positions], atol=.006, rtol=0)
            and np.allclose(expected[[7, 15]], actual[[7, 15]], atol=.04, rtol=0))


def preview_episode(adapter, policy, layout, directory, trace_path):
    from utils.save_file import VideoStreamWriter

    adapter.reset_batch([layout])
    policy.reset()
    raw = adapter.raw_observations[0]
    episode_stem = trace_path.stem.removesuffix("_trace")
    writers = {}
    actions, states = [], []
    success, score = False, 0.0
    terminated = truncated = False
    try:
        for camera in CAMERAS:
            height, width, channels = raw["vision"][camera]["color"].shape
            path = directory / f".{episode_stem}_{camera}.mp4"
            writers[camera] = VideoStreamWriter(str(path), height, width, channels,
                                                fps=adapter.task.online_obs.collect_freq)
        while True:
            raw = adapter.raw_observations[0]
            states.append(replay_state(adapter))
            for camera, writer in writers.items():
                writer.append(raw["vision"][camera]["color"])
            if terminated or truncated:
                break
            action = policy.predict([raw])[0, 0]
            actions.append(action.copy())
            _, _, terminated, truncated, info = adapter.step_batch([action], [0])[0]
            success, score = info["success"], info["external_score"]
        tag = "success" if success else "fail"
        for camera, writer in writers.items():
            writer.close(announce=False)
            Path(writer.out_path).replace(directory / f"{episode_stem}_{camera}_{tag}.mp4")
    finally:
        for writer in writers.values():
            writer.abort()
    np.savez_compressed(trace_path, actions=np.asarray(actions, dtype=np.float32), states=np.asarray(states))
    return {"layout_id": layout, "success": success, "score": score}, list(range(len(states)))


def _validate_layout(layout, layout_count):
    if type(layout) is not int or not 0 <= layout < layout_count:
        raise ValueError(f"Unknown layout {layout} in the saved layout family ({layout_count} layouts)")


def run_preview(adapter, request, directory, layout_count):
    from starter.policies.runtime import Policy, seed_everything

    checkpoint = request["checkpoint"]
    if checkpoint_stamp(checkpoint) != request["checkpoint_stamp"]:
        raise ValueError("Checkpoint changed after the preview was queued")
    policy = Policy(checkpoint, "cuda:0", temporal_agg_window=request["temporal_agg_window"])
    layouts = request.get("layouts")
    if layouts is None:
        layouts = list(range(min(request["count"], layout_count)))
    details, frames = {}, {}
    directory.mkdir()
    for episode, layout in enumerate(layouts):
        _validate_layout(layout, layout_count)
        seed_everything(layout)
        details[str(episode)], frames[str(episode)] = preview_episode(
            adapter, policy, layout, directory, directory / f"episode_{episode:07d}_trace.npz"
        )
        print(json.dumps({"preview": episode, **details[str(episode)]}), flush=True)
    write_json(directory / "_result.json", {"details": details})
    write_json(directory / "frame_steps.json", frames)
    write_json(directory / "preview.json", {
        key: request[key] for key in (
            "checkpoint", "checkpoint_stamp", "task", "env_cfg", "layout_seed", "temporal_agg_window",
        )
    })


def save_handoff_videos(source, output, row, recording, final_vision):
    import cv2
    from utils.save_file import VideoStreamWriter

    fps = float(recording.attrs["frequency"])
    prefix_frames = row["video_frame"]
    cameras, errors = [], {}
    for camera in CAMERAS:
        clip = source / f"{output.stem}_{camera}_fail.mp4"
        final_frame = final_vision[camera]["color"]
        frames = recording.get(f"vision/{camera}/colors", ())
        video = output.with_name(f"{output.stem}_correction_{camera}.mp4")
        temporary = video.with_name(f".{video.name}")
        capture = writer = None
        try:
            writer = VideoStreamWriter(str(temporary), *final_frame.shape, fps=fps)
            if prefix_frames:
                capture = cv2.VideoCapture(str(clip))
                if not capture.isOpened():
                    raise ValueError(f"Cannot open learner video: {clip.name}")
                if not np.isclose(capture.get(cv2.CAP_PROP_FPS), fps, atol=.01, rtol=0):
                    raise ValueError(f"Learner and expert frame rates differ: {clip.name}")
                for _ in range(prefix_frames):
                    available, frame = capture.read()
                    if not available:
                        raise ValueError(f"Learner video ends before the marked frame: {clip.name}")
                    writer.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            for index in range(int(recording.attrs["expert_start_frame"]), len(frames)):
                writer.append(frames[index])
            writer.append(final_frame)
            writer.close(announce=False)
            temporary.replace(video)
            cameras.append(camera)
        except (OSError, ValueError, cv2.error) as exc:
            errors[camera] = str(exc)
        finally:
            if capture is not None:
                capture.release()
            if writer is not None:
                writer.abort()
    return {"video_prefix_s": prefix_frames / fps, "video_cameras": cameras, "video_errors": errors}


def replay_handoff(adapter, source, directory, row, layout_count, *, preserve_stack=True):
    from starter.policies.runtime import seed_everything

    episode, layout = row["episode_id"], row["layout_id"]
    step = row["after_control_step"]
    _validate_layout(layout, layout_count)
    trace_path = source / f"episode_{episode:07d}_trace.npz"
    with np.load(trace_path) as trace:
        actions, states = trace["actions"], trace["states"]
    if type(step) is not int or not 0 <= step < len(actions):
        raise ValueError("Choose a frame before the learner episode terminates")
    seed_everything(layout)
    adapter.reset_batch([layout])
    expert = V04Expert(adapter.task)
    def save_prefix(recording):
        for index, action in enumerate(actions[:step]):
            _append_frame(recording, adapter.raw_observations[0], unpack_ee_action(action), index)
            _, _, terminated, truncated, _ = adapter.step_batch([action], [0])[0]
            if terminated or truncated:
                raise ValueError("Replay terminated before the marked step")
        if not matched_state(states[step], replay_state(adapter)):
            raise ValueError("Replay diverged from the preview at the marked step")

    output = directory / f"episode_{episode:07d}.hdf5"
    record = partial(save_handoff_videos, source, output, row)
    return expert.run(output=output, seed=layout, steps_before=step, preserve_stack=preserve_stack,
                      save_prefix=save_prefix, save_video=record)


def run_request(adapter, request_path, layout_count):
    request = json.loads(Path(request_path).read_text())
    directory = Path(request["directory"])
    if request["mode"] == "preview":
        run_preview(adapter, request, directory, layout_count)
        return
    if request["mode"] != "handoff":
        raise ValueError(f"Unknown simulator operation: {request['mode']}")
    source = Path(request["source"])
    meta = json.loads((source / "preview.json").read_text())
    if any(request[key] != meta[key] for key in ("checkpoint", "checkpoint_stamp", "task", "env_cfg", "layout_seed")):
        raise ValueError("The replay settings do not match the recorded preview")
    directory.mkdir()
    details = []
    result_file = directory / "_handoff_result.json"
    for row in request["handoffs"]:
        try:
            result = replay_handoff(adapter, source, directory, row, layout_count,
                                    preserve_stack=request.get("preserve_stack", True))
        except ValueError as exc:
            result = {"success": False, "error": str(exc)}
        details.append({"episode_id": row["episode_id"], "layout_id": row["layout_id"],
                        "after_control_step": row["after_control_step"], **result})
        write_json(result_file, details)
        print(json.dumps(details[-1], ensure_ascii=False), flush=True)


def train_request(path):
    from starter.config import load_config
    from starter.paths import REPO_ROOT
    from starter.policies.offline import train
    from starter.policies.runtime import load_payload

    request = json.loads(Path(path).read_text())
    checkpoint = request["checkpoint"]
    if checkpoint_stamp(checkpoint) != request["checkpoint_stamp"]:
        raise ValueError("Checkpoint changed after training was queued")
    kind = load_payload(checkpoint)["kind"]
    config_name = "act.yaml" if kind == "act" else "env.yaml"
    config = load_config(REPO_ROOT / "configs" / config_name)
    config.update(init_checkpoint=checkpoint, resume=None, epochs=request["epochs"],
                  correction_files=request["correction_files"], correction_groups=request.get("correction_groups"),
                  output_root=request["directory"])
    result = train(kind, config)
    write_json(Path(request["directory"]) / "_training_result.json", {"checkpoint": str(result)})


if __name__ == "__main__":
    train_request(sys.argv[1])
