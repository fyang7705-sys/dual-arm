import runpy
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest

from starter.data.demos import ChunkDataset, normalization_stats
from starter.experts.v04 import CAMERAS, V04Expert, _append_frame, _world_points
from starter.handoffs import save_handoff_videos
from starter.interfaces import ARM_KEYS, ARM_WIDTHS, BLOCK_LABELS
from starter.paths import REPO_ROOT


def test_v04_rgbd_and_demonstration(tmp_path):
    extrinsics = np.eye(4)
    extrinsics[:3, 3] = [1, 2, 3]
    camera = {
        "depth": np.array([[np.inf, 2.0], [3.0, 0.0]]),
        "intrinsic_matrix": np.eye(3),
        "extrinsic_matrix": extrinsics,
        "color": np.full((16, 16, 3), 64, dtype=np.uint8),
    }
    np.testing.assert_allclose(_world_points(camera), [[3, 2, 1], [1, -1, 0]])

    raw = {"vision": {name: camera for name in CAMERAS}}
    path = tmp_path / "episode_0.hdf5"
    with h5py.File(path, "w") as episode:
        for frame in range(2):
            raw["state"] = {key: np.full(width, frame) for key, width in zip(ARM_KEYS, ARM_WIDTHS)}
            action = {key: state + 10 for key, state in raw["state"].items()}
            _append_frame(episode, raw, action, frame)
        np.testing.assert_allclose(episode["state/left_ee_pose"][:, 0], [0, 1])
        np.testing.assert_allclose(episode["action/left_ee_pose"][:, 0], [10, 11])

    stats = normalization_stats([path])
    item = ChunkDataset([path], 2, 16, stats, camera_names=CAMERAS)[0]
    assert item["image"].shape == (3, 3, 16, 16)
    assert item["state"].shape == (16,)
    assert item["action"].shape == (2, 16)
    np.testing.assert_allclose(item["image"], 64 / 255)


def test_simulator_detection_distinguishes_stacked_and_occluded_blocks():
    positions = {
        "block_0": np.array([.20, -.15, .02]),
        "block_1": np.array([.20, -.15, .06]),
        "block_2": np.array([.30, -.23, .02]),
    }
    reset_positions = positions.copy()
    vertices = np.array([[x, y, z] for x in (-.02, .02) for y in (-.02, .02) for z in (-.02, .02)])
    layout = SimpleNamespace(
        get_instance_name=lambda env, label: label,
        get_instance_pose=lambda env, inst_name, relative: (positions[inst_name], [1, 0, 0, 0]),
        get_scene_object=lambda env, name: SimpleNamespace(
            sample_mesh_vertices=lambda: (vertices + reset_positions[name],)
        ),
    )
    expert = V04Expert.__new__(V04Expert)
    expert.task = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=layout))
    expert.base_from_world = np.array([
        [0, 1, 0, .4],
        [-1, 0, 0, -.3],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    expert.block_bounds = expert._block_bounds_at_reset()
    positions["block_2"] = np.array([.31, -.25, .02])

    blocks = expert.get_simulator_blocks()
    assert [block["label"] for block in blocks] == list(BLOCK_LABELS)
    np.testing.assert_allclose(
        [[block["x"], block["y"], block["ztop"], block["zlow"]] for block in blocks],
        [[.25, -.5, .04, 0], [.25, -.5, .08, .04], [.15, -.61, .04, 0]],
        atol=1e-8,
    )


def test_v04_geometry_fallback_preserves_measured_grasp_poses():
    def segment(label, center):
        points = np.array([
            (center + x, y, z)
            for x in np.linspace(-.02, .02, 6)
            for y in np.linspace(-.02, .02, 6)
            for z in (0, .04)
        ])
        return SimpleNamespace(label=label, points=points, score=1.0)

    visible = [segment("block_2", .46), segment("block_0", .24)]
    geometry = [
        {"label": "block_0", "x": .25, "y": 0., "ztop": .041, "zlow": 0., "yaw": .3, "score": 1.},
        {"label": "block_1", "x": .31, "y": 0., "ztop": .041, "zlow": 0., "yaw": .3, "score": 1.},
        {"label": "block_2", "x": .48, "y": 0., "ztop": .041, "zlow": 0., "yaw": .3, "score": 1.},
    ]
    state = SimpleNamespace(
        base_frame="primary_base",
        joint_positions={arm: np.zeros(7) for arm in ("primary", "secondary")},
        end_effector_poses={arm: SimpleNamespace(position=(0, i * .9, 0))
                            for i, arm in enumerate(("primary", "secondary"))},
    )

    def run(**overrides):
        api = {
            "get_robot_state": lambda: state,
            "get_task_context": lambda: SimpleNamespace(
                language="Stack blocks", metadata={"episode_steps_remaining": 0}),
            "MotionStrategy": SimpleNamespace,
            "Pose": lambda *args: args,
            "segment_text": lambda *_: SimpleNamespace(ok=True, segmentations=visible),
            "mask_to_point_cloud": lambda candidate, *_args, **_kwargs: candidate,
            "solve_ik": lambda *_args, **_kwargs: SimpleNamespace(ok=False),
            **overrides,
        }
        return runpy.run_path(str(REPO_ROOT / "v04_inhand_rect.py"), init_globals=api)["result"]

    original = run()
    filled = run(get_simulator_blocks=lambda: geometry)
    assert original["n_blocks"] == 2
    assert filled["n_blocks"] == 3 and filled["geometry_added"] == 1
    assert [block["label"] for block in filled["blocks0"]] == ["block_2", "block_0", "block_1"]
    for measured, unchanged in zip(filled["blocks0"], original["blocks0"]):
        assert {key: measured[key] for key in unchanged} == unchanged
    assert filled["blocks0"][2]["x"] == geometry[1]["x"]

    visible.append(segment("block_1", .31))

    def unexpected():
        pytest.fail("the original three-block depth path should not consult simulator geometry")

    assert run(get_simulator_blocks=unexpected)["blocks0"] == run()["blocks0"]


@pytest.mark.parametrize(("preserve", "gap", "keeps_stack"), [(True, 0., True),
                                                           (False, 0., False),
                                                           (True, .02, False)])
def test_v04_only_moves_the_remaining_block_when_two_are_supported(preserve, gap, keeps_stack):
    cubes = [
        {"label": "block_0", "x": .40, "y": .104, "ztop": .08 + gap, "zlow": .04 + gap},
        {"label": "block_1", "x": .41, "y": .23, "ztop": .04, "zlow": 0.},
        {"label": "block_2", "x": .40, "y": .10, "ztop": .04, "zlow": 0.},
    ]
    for block in cubes:
        block.update(yaw=0., score=1.)
    arms = ("primary", "secondary")
    state = SimpleNamespace(
        base_frame="primary_base",
        joint_positions={arm: np.zeros(7) for arm in arms},
        end_effector_poses={arm: SimpleNamespace(position=(0, .4 * i, 0))
                            for i, arm in enumerate(arms)},
        gripper_positions={arm: 1. for arm in arms},
    )
    done = SimpleNamespace(ok=True, steps_executed=1, error=None, terminated=False, truncated=False)

    budget = [250]

    def grip(arm, opening):
        if opening == 1 and state.gripper_positions[arm] == .4:
            budget[0] = 0
        state.gripper_positions[arm] = opening
        return done

    api = {
        "get_robot_state": lambda: state,
        "get_task_context": lambda: SimpleNamespace(language="Stack blocks", metadata={"episode_steps_remaining": budget[0]}),
        "MotionStrategy": SimpleNamespace,
        "Pose": lambda *args: args,
        "segment_text": lambda *_: SimpleNamespace(ok=True, segmentations=[]),
        "get_simulator_blocks": lambda: cubes,
        "preserve_existing_stack": preserve,
        "solve_ik": lambda *_args, **_kwargs: done,
        "move_to_pose": lambda *_args, **_kwargs: done,
        "move_to_joints": lambda *_args, **_kwargs: done,
        "open_gripper": lambda *, arm: grip(arm, 1.),
        "close_gripper": lambda *, arm: grip(arm, .4),
    }
    report = runpy.run_path(str(REPO_ROOT / "v04_inhand_rect.py"), init_globals=api)["result"]

    if keeps_stack:
        assert report["existing_stack"] == ["block_2", "block_0"]
        assert report["remaining_block"] == "block_1"
        assert report["existing_stack_preserved"]
        assert report["plan"] == "existing_stack_recovery"
        assert report["verify"][0]["levels"] == 2
        assert len(report["events"]) == 1
        assert report["events"][0]["move"] == "rec0"
        assert report["events"][0]["src"] == [.41, .23, .04]
        assert report["events"][0]["dst"] == [.40, .104, .08]
        assert report["block_height"] == .04
    else:
        assert "existing_stack" not in report
        assert len(report["plan"]["moves"]) == 2


def test_expert_releases_and_homes_before_planning():
    expert = V04Expert.__new__(V04Expert)
    reward = SimpleNamespace(get_reward=lambda **_: [0], get_score=lambda **_: [0])
    expert.task = SimpleNamespace(reward_manager=reward)
    expert.robots = {"primary": None, "secondary": None}
    expert.home = SimpleNamespace(joint_positions={arm: np.zeros(7) for arm in expert.robots})
    expert.interval = 10
    expert.start_step = expert.steps = 25
    expert.success = expert.terminated = expert.truncated = False
    events = []

    def result():
        start = expert.steps
        expert.steps += 2
        return expert._result(start, True)

    def open_gripper(arm, target):
        events.append(("open", arm))
        assert target == 1
        return result()

    def home(target, *, tolerance, max_steps, arm):
        events.append(("home", arm))
        np.testing.assert_array_equal(target, expert.home.joint_positions[arm])
        return result()

    def plan():
        events.append(("plan", None))
        return {"calls": []}

    expert._opening = lambda arm: 0 if arm == "secondary" else 1
    expert._joints = lambda arm: np.ones(7) if arm == "secondary" else np.zeros(7)
    expert._set_gripper = open_gripper
    expert.move_to_joints = home
    expert._run_policy = plan

    report = expert._run(reset_arms=True)
    assert events == [("open", "secondary"), ("home", "secondary"), ("plan", None)]
    assert report["arm_reset_steps"] == report["control_steps"] == 4
    assert report["physics_steps"] == 40
    assert [call["name"] for call in report["calls"]] == [
        "handoff_open:secondary", "handoff_home:secondary",
    ]


@pytest.mark.parametrize("success", [True, False])
def test_handoff_combines_video_and_keeps_only_successful_training_data(tmp_path, monkeypatch, success):
    monkeypatch.syspath_prepend(str(REPO_ROOT / "third_party/RoboDojo"))
    from utils.save_file import VideoStreamWriter

    def observation(color, state):
        return {
            "vision": {cam: {"color": np.full((16, 16, 3), color, dtype=np.uint8)} for cam in CAMERAS},
            "state": {key: np.full(width, state) for key, width in zip(ARM_KEYS, ARM_WIDTHS)},
        }

    def append(recording, index, color, state):
        raw = observation(color, state)
        _append_frame(recording, raw, {key: value + 10 for key, value in raw["state"].items()}, index)

    output = tmp_path / "episode_0000000.hdf5"
    for cam in CAMERAS:
        clip = tmp_path / f"{output.stem}_{cam}_fail.mp4"
        writer = VideoStreamWriter(str(clip), 16, 16, 3, fps=25)
        for color in (30, 70, 110):
            writer.append(observation(color, 0)["vision"][cam]["color"])
        writer.close(announce=False)

    def prefix(recording):
        append(recording, 0, 30, 0)
        append(recording, 1, 70, 1)

    expert = V04Expert.__new__(V04Expert)
    expert.task = SimpleNamespace(dt=.01)
    expert.interval = 4
    expert.limit = 5
    expert._observation = lambda: observation(210, 3)

    def run(*, reset_arms=False):
        append(expert.episode, expert.steps - expert.record_start, 170, 2)
        expert.steps += 1
        return {"success": success, "control_steps": 1}

    expert._run = run
    report = expert.run(
        output=output, steps_before=2, save_prefix=prefix,
        save_video=lambda recording, final: save_handoff_videos(
            tmp_path, output, {"video_frame": 2}, recording, final
        ),
    )

    assert report["video_errors"] == {}
    assert report["video_prefix_s"] == .08
    assert output.exists() is success
    if success:
        assert report["training_frames"] == 3
        with h5py.File(output) as recording:
            assert recording.attrs["expert_start_frame"] == 2
            np.testing.assert_array_equal(recording["action/left_ee_pose"][:, 0], [10, 11, 12])
        stats = normalization_stats([output])
        dataset = ChunkDataset([output], 2, 16, stats, camera_names=CAMERAS)
        assert len(dataset) == 3
        np.testing.assert_array_equal(dataset[1]["valid"], [True, True])

    for cam in CAMERAS:
        video = tmp_path / f"{output.stem}_correction_{cam}.mp4"
        capture = cv2.VideoCapture(str(video))
        colors = []
        for _ in range(4):
            available, frame = capture.read()
            assert available
            colors.append(frame.mean())
        assert not capture.read()[0]
        capture.release()
        np.testing.assert_allclose(colors, [30, 70, 170, 210], atol=3)
