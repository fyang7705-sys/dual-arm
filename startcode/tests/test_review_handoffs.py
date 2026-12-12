import json
from types import SimpleNamespace

import pytest

from scripts.review_handoffs import Workbench


def test_evaluation_uses_configured_agg_window_unless_overridden(tmp_path, monkeypatch):
    checkpoint = tmp_path / "policy_best.ckpt"
    checkpoint.touch()
    bench = Workbench(None, checkpoint, tmp_path / "handoffs.json")
    monkeypatch.setattr(bench, "_start", lambda operation, request, directory: request)

    assert bench.data()["default_temporal_agg_window"] == 8
    assert bench.evaluate(5)["temporal_agg_window"] == 8
    assert bench.evaluate(5, 4)["temporal_agg_window"] == 4
    with pytest.raises(ValueError, match="agg_window"):
        bench.evaluate(5, 0)


def test_video_folder_can_change_while_preview_runs(tmp_path, monkeypatch):
    checkpoint = tmp_path / "policy_best.ckpt"
    checkpoint.touch()
    original = tmp_path / "original"
    alternate = tmp_path / "alternate"
    preview = tmp_path / "preview"
    preview.mkdir()
    (preview / "_result.json").write_text('{"details": {"0": {"success": false}}}')

    def review_for(path):
        meta = {"eval_run": str(path)}
        return SimpleNamespace(meta=meta, data=lambda: {"episodes": [], **meta})

    first_review = review_for(original)
    bench = Workbench(first_review, checkpoint, tmp_path / "handoffs.json")
    bench.job = {"state": "running"}
    monkeypatch.setattr(bench, "_open", review_for)
    monkeypatch.setattr("scripts.review_handoffs.subprocess.run", lambda *args, **kwargs: None)

    assert bench.configure({"run": str(alternate)})["eval_run"] == str(alternate)
    assert bench.checkpoint == checkpoint
    with pytest.raises(ValueError, match="请等待当前任务完成"):
        bench.configure({"checkpoint": ""})

    bench._execute(
        {"mode": "preview", "directory": str(preview), "task": "stack_blocks",
         "env_cfg": "arx_x5", "layout_seed": 0},
        tmp_path / "request.json",
        tmp_path / "preview.log",
        first_review,
    )

    assert bench.data()["eval_run"] == str(alternate)
    assert bench.job["state"] == "done"
    assert bench.job["run"] == str(preview)


def test_training_metrics_follow_current_batch_and_reload_from_disk(tmp_path):
    bench = Workbench(None, None, tmp_path / "handoffs.json")

    def metrics_for(batch):
        run = tmp_path / "training" / batch / "act/offline/seed0/run"
        run.mkdir(parents=True)
        return run / "metrics.jsonl"

    old = metrics_for("2026-12-07_10-00-00_000000")
    epoch_one = {"epoch": 1, "train_loss": 0.3, "validation_loss": 0.4}
    epoch_two = {"epoch": 2, "train_loss": 0.2, "validation_loss": 0.35,
                 "validation_original_loss": 0.3, "validation_correction_loss": 0.5}
    old.write_text(json.dumps(epoch_one) + "\n")

    batch = "2026-12-07_10-30-00_000000"
    bench.job = {"operation": "train", "id": batch, "state": "running"}
    assert bench.data()["training_metrics"] == {"id": batch, "epochs": [], "checkpoint": None}

    metrics = metrics_for(batch)
    metrics.write_text(json.dumps(epoch_one) + "\n" + json.dumps(epoch_two)[:-1])
    assert bench.data()["training_metrics"]["epochs"] == [epoch_one]

    with metrics.open("a") as handle:
        handle.write("}\n")
    checkpoint = metrics.parent / "policy_last.ckpt"
    (tmp_path / "training" / batch / "_training_result.json").write_text(
        json.dumps({"checkpoint": str(checkpoint)})
    )
    restored = Workbench(None, None, tmp_path / "handoffs.json")
    assert restored.data()["training_metrics"] == {
        "id": batch, "epochs": [epoch_one, epoch_two], "checkpoint": str(checkpoint)
    }


def test_training_combines_selected_saved_batches_without_duplicate_captures(tmp_path, monkeypatch):
    checkpoint = tmp_path / "policy_best.ckpt"
    checkpoint.touch()
    bench = Workbench(None, checkpoint, tmp_path / "handoffs.json")
    monkeypatch.setattr(bench, "_start", lambda operation, request, directory: request)

    def save_batch(batch, step, success=True):
        directory = tmp_path / "corrections" / batch
        directory.mkdir(parents=True)
        recording = directory / "episode_0000000.hdf5"
        recording.touch()
        row = {"episode_id": 0, "layout_id": 7, "after_control_step": step,
               "success": success, "training_frames": 5}
        (directory / "_handoff_result.json").write_text(json.dumps([row]))
        directory.with_suffix(".json").write_text(json.dumps({"source": f"/previews/{directory.parent.name}",
            "task": "stack_blocks", "env_cfg": "arx_x5", "layout_seed": 0}))
        return str(recording)

    first = "preview-a/2026-12-07_10-00-00_000000"
    repeat = "preview-a/2026-12-07_11-00-00_000000"
    second = "preview-b/2026-12-07_12-00-00_000000"
    save_batch(first, 20)
    kept = save_batch(repeat, 20)
    other = save_batch(second, 24)
    save_batch("preview-c/2026-12-07_13-00-00_000000", 25, success=False)
    assert [batch["id"] for batch in bench.data()["correction_batches"]] == [second, repeat, first]

    request = bench.train(5, [first, repeat, second], use_current=False)
    assert request["correction_files"] == [kept, other]
    assert request["correction_groups"][kept] == request["correction_groups"][other]
    with pytest.raises(ValueError, match="已不可用"):
        bench.train(5, ["unknown"], use_current=False)
