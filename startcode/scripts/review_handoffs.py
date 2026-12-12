#!/usr/bin/env python3
"""Review failed RoboDojo eval episodes and save manual expert handoffs."""

import argparse
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
PAGE = Path(__file__).with_suffix(".html")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from starter.config import load_config


def video_info(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=nb_frames,avg_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return int(stream["nb_frames"]), float(Fraction(stream["avg_frame_rate"]))


def load_run(run):
    details = json.loads((run / "_result.json").read_text())["details"]
    # Optional recorder sidecar keyed by evaluation episode ID. Values give the
    # number of applied learner control steps visible in each video frame.
    step_file = run / "frame_steps.json"
    steps = json.loads(step_file.read_text()) if step_file.exists() else {}
    episodes = {}
    for key, detail in sorted(details.items(), key=lambda pair: int(pair[0])):
        if detail["success"]:
            continue
        episode = int(key)
        clips = {cam: run / f"episode_{episode:07d}_{cam}_fail.mp4" for cam in CAMERAS}
        if not clips["cam_head"].is_file():
            continue
        clips = {cam: path for cam, path in clips.items() if path.is_file()}
        frames, fps = video_info(clips["cam_head"])
        if frames < 1 or fps <= 0:
            raise ValueError(f"Invalid video timing for episode {episode}")
        frame_steps = steps.get(str(episode))
        if frame_steps is not None and (
            not isinstance(frame_steps, list) or len(frame_steps) != frames
            or any(type(value) is not int or value < 0 for value in frame_steps)
            or any(right < left for left, right in zip(frame_steps, frame_steps[1:]))
        ):
            raise ValueError(f"Invalid frame_steps.json mapping for episode {episode}")
        episodes[episode] = {"layout_id": detail["layout_id"], "score": detail["score"],
                             "frames": frames, "fps": fps, "clips": clips, "frame_steps": frame_steps}
    if not episodes:
        raise ValueError(f"No failed episodes with a head-camera video in {run}")
    return episodes


def atomic_json(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


class Review:
    def __init__(self, run, output, checkpoint):
        self.episodes = load_run(run)
        preview = run / "preview.json"
        if preview.is_file():
            self.meta = {**json.loads(preview.read_text()), "eval_run": str(run), "action_type": "ee"}
        else:
            config = re.fullmatch(r"(\d+)_ckpt_name=(.*),action_type=(.*)", run.parent.name)
            if not config:
                raise ValueError("Choose a RoboDojo eval directory or a workbench preview folder")
            self.meta = {"task": run.parents[3].name, "env_cfg": run.parents[1].name,
                         "layout_seed": int(config[1]), "checkpoint_label": config[2],
                         "checkpoint": str(checkpoint) if checkpoint else None,
                         "action_type": config[3], "eval_run": str(run)}
        self.preview_window = self.meta.get("temporal_agg_window")
        if preview.is_file() and self.preview_window is None:
            request_path = run.with_name(f"{run.name}.json")
            try:
                request = json.loads(request_path.read_text())
            except (OSError, ValueError):
                request = {}
            if isinstance(request, dict) and request.get("directory") == str(run):
                self.preview_window = request.get("temporal_agg_window")
        self.output = output
        self.lock = Lock()
        self.selected = {}
        if output.exists():
            stored = json.loads(output.read_text())
            if any(stored.get(key) != value for key, value in self.meta.items() if key != "checkpoint"):
                raise ValueError(f"{output} belongs to a different evaluation run or checkpoint")
            saved_checkpoint = stored.get("checkpoint")
            recorded_checkpoint = self.meta.get("checkpoint")
            if saved_checkpoint and recorded_checkpoint and saved_checkpoint != recorded_checkpoint:
                raise ValueError(f"{output} belongs to a different checkpoint")
            self.meta["checkpoint"] = recorded_checkpoint or saved_checkpoint
            self.selected = {row["episode_id"]: row for row in stored["handoffs"]}

    def data(self):
        with self.lock:
            return {**self.meta, "preview_temporal_agg_window": self.preview_window,
                    "output": str(self.output), "episodes": [
                {"episode_id": episode, **{key: value for key, value in item.items() if key != "clips"},
                 "cameras": list(item["clips"]), "selection": self.selected.get(episode)}
                for episode, item in self.episodes.items()
            ]}

    def select(self, data):
        episode, frame = data["episode_id"], data["video_frame"]
        if type(episode) is not int or type(frame) is not int:
            raise ValueError("Episode and frame must be integers")
        item = self.episodes[episode]
        camera, note = data["camera"], data["note"]
        if not 0 <= frame < item["frames"] or camera not in item["clips"]:
            raise ValueError("Unknown camera or frame outside this video")
        if not isinstance(note, str) or len(note) > 500:
            raise ValueError("Note must be at most 500 characters")
        steps = item["frame_steps"]
        step = steps[frame] if steps is not None else None
        if step is not None and step == steps[-1]:
            raise ValueError("请选择结束之前的帧，保留专家接手的时间")
        row = {"episode_id": episode, "layout_id": item["layout_id"], "video_frame": frame,
               "video_time_s": round(frame / item["fps"], 6), "camera": camera, "note": note,
               "after_control_step": step}
        with self.lock:
            updated = self.selected | {episode: row}
            atomic_json(self.output, {**self.meta, "handoffs": [updated[k] for k in sorted(updated)]})
            self.selected = updated
        return row


class Workbench:
    def __init__(self, review, checkpoint, output):
        self.review = review
        self.checkpoint = checkpoint
        self.output = output
        self.job = None
        self.lock = Lock()
        self.config = load_config(ROOT / "configs/eval_host.yaml")
        self.default_temporal_agg_window = int(self.config["temporal_agg_window"])

    def choices(self):
        checkpoints = sorted(ROOT.glob("outputs/**/*.ckpt"), key=lambda item: item.stat().st_mtime_ns, reverse=True)
        dojo = Path(os.environ.get("ROBODOJO_ROOT", ROOT / "third_party/RoboDojo"))
        runs = list((dojo / "eval_result").glob("*/*/*/*/*/*/_result.json"))
        runs.extend((self.output.parent / "previews").glob("*/_result.json"))
        return {"checkpoints": [str(item) for item in checkpoints[:80]],
                "runs": [str(item.parent) for item in sorted(runs, reverse=True)[:80]]}

    def _open(self, run):
        key = sha256(str(run).encode()).hexdigest()[:12]
        output = self.output.with_name(f"{self.output.stem}.{run.name}.{key}{self.output.suffix}")
        return Review(run, output, None)

    def configure(self, data):
        with self.lock:
            checkpoint = self.checkpoint
            if "checkpoint" in data:
                value = data["checkpoint"]
                checkpoint = Path(value).expanduser().resolve() if value else None
                if checkpoint != self.checkpoint:
                    self._idle()
                    if checkpoint and (not checkpoint.is_file() or checkpoint.suffix != ".ckpt"):
                        raise ValueError(f"找不到 checkpoint 文件：{checkpoint}")
            run = data.get("run")
            review = self.review
            if run:
                path = Path(run).expanduser().resolve()
                if not review or str(path) != review.meta["eval_run"]:
                    review = self._open(path)
            self.review = review
            self.checkpoint = checkpoint
        return self.data()

    def _idle(self):
        if self.job and self.job["state"] == "running":
            raise ValueError("请等待当前任务完成")

    def _corrections_root(self, review):
        key = sha256(review.meta["eval_run"].encode()).hexdigest()[:12]
        return self.output.parent / "corrections" / key

    def _saved_correction(self, directory, row):
        saved = directory / f"episode_{row['episode_id']:07d}.hdf5"
        if row["success"] and row.get("training_frames") and saved.is_file():
            return str(saved)

    def _saved_batches(self):
        root = self.output.parent / "corrections"
        results = sorted(root.glob("*/*/_handoff_result.json"), key=lambda path: path.parent.name)
        for result in results:
            directory = result.parent
            try:
                rows = json.loads(result.read_text())
            except FileNotFoundError:
                continue
            files = [(row, path) for row in rows if (path := self._saved_correction(directory, row))]
            if files:
                try:
                    request = json.loads(directory.with_suffix(".json").read_text())
                except FileNotFoundError:
                    request = {}
                yield directory.relative_to(root).as_posix(), request, files

    def _handoff_results(self):
        if self.review:
            for result in sorted(self._corrections_root(self.review).glob("*/_handoff_result.json")):
                for row in json.loads(result.read_text()):
                    yield result.parent, row

    def correction_files(self, results=None):
        by_episode = {}
        for directory, row in self._handoff_results() if results is None else results:
            selected = self.review.selected.get(row["episode_id"])
            if (selected and row["layout_id"] == selected["layout_id"]
                    and row["after_control_step"] == selected["after_control_step"]):
                saved = self._saved_correction(directory, row)
                if saved:
                    by_episode[row["episode_id"]] = saved
        return list(by_episode.values())

    def _training_corrections(self, selected_batches, use_current):
        current = set(self.correction_files()) if use_current else set()
        available = set()
        captures = {}
        for batch, request, files in self._saved_batches():
            available.add(batch)
            family = [request.get("task", self.config["task"]), request.get("env_cfg", self.config["env_cfg"]),
                      request.get("layout_seed", self.config["seed"])]
            source = batch.split("/", 1)[0]
            for row, path in files:
                if batch in selected_batches or path in current:
                    key = (source, row["episode_id"], row["after_control_step"])
                    captures[key] = (path, json.dumps([*family, row["layout_id"]]))
        if selected_batches - available:
            raise ValueError("所选专家数据批次已不可用，请刷新后重选")
        return dict(captures.values())

    def _training_metrics(self, job):
        parent = self.output.parent / "training"
        if job and job.get("operation") == "train":
            batch = parent / job["id"]
        else:
            latest = max(parent.glob("*/*/offline/seed*/*/metrics.jsonl"), default=None)
            if latest is None:
                return None
            batch = parent / latest.relative_to(parent).parts[0]

        metrics = max(batch.glob("*/offline/seed*/*/metrics.jsonl"), default=None)
        epochs = []
        if metrics is not None:
            with metrics.open(encoding="utf-8") as handle:
                for line in handle:
                    # The trainer may still be appending the final line.
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    fields = ("epoch", "train_loss", "validation_loss", "validation_original_loss",
                              "validation_correction_loss")
                    epochs.append({key: row[key] for key in fields if key in row})
        result = batch / "_training_result.json"
        checkpoint = json.loads(result.read_text())["checkpoint"] if result.is_file() else None
        return {"id": batch.name, "epochs": epochs, "checkpoint": checkpoint}

    def data(self):
        with self.lock:
            job = self.job.copy() if self.job else None
            data = self.review.data() if self.review else {"episodes": []}
            checkpoint = str(self.checkpoint) if self.checkpoint else None
            results = list(self._handoff_results())
            corrections = len(self.correction_files(results))
            batches = [{"id": batch, "preview": Path(request["source"]).name if request.get("source") else None,
                        "count": len(files)} for batch, request, files in reversed(list(self._saved_batches()))]
            latest = {row["episode_id"]: (directory, row) for directory, row in results}
            for episode in data["episodes"]:
                attempt = latest.get(episode["episode_id"])
                if attempt:
                    directory, row = attempt
                    fields = ("success", "score", "after_control_step", "control_steps", "n_blocks",
                              "plan", "calls", "events", "verify", "error", "video_prefix_s", "video_errors",
                              "training_frames")
                    cameras = [
                        cam for cam in CAMERAS
                        if correction_clip(directory, episode["episode_id"], cam).is_file()
                    ]
                    episode["handoff"] = {key: row[key] for key in fields if key in row}
                    episode["handoff"].update(batch=directory.name, cameras=cameras, log=str(directory.with_suffix(".log")))
        return {**data, "job": job, "evaluation_checkpoint": checkpoint, "correction_count": corrections,
                "correction_batches": batches, "default_temporal_agg_window": self.default_temporal_agg_window,
                "training_metrics": self._training_metrics(job)}

    def _start(self, operation, request, parent):
        self._idle()
        run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        parent.mkdir(parents=True, exist_ok=True)
        directory = parent / run_id
        log = parent / f"{run_id}.log"
        spec = parent / f"{run_id}.json"
        request.update(mode=operation, directory=str(directory))
        atomic_json(spec, request)
        self.job = {"id": run_id, "operation": operation, "state": "running", "log": str(log)}
        if operation == "preview":
            self.job["temporal_agg_window"] = request["temporal_agg_window"]
        Thread(target=self._execute, args=(request, spec, log, self.review), daemon=True).start()
        return self.job.copy()

    def _selected_model(self):
        if not self.checkpoint:
            raise ValueError("请先选择 checkpoint")
        stat = self.checkpoint.stat()
        return {"checkpoint": str(self.checkpoint), "checkpoint_stamp": [stat.st_size, stat.st_mtime_ns]}

    def evaluate(self, count, temporal_agg_window=None):
        if type(count) is not int or count < 1:
            raise ValueError("测评回合数必须为正整数")
        window = self.default_temporal_agg_window if temporal_agg_window is None else temporal_agg_window
        if type(window) is not int or window < 1:
            raise ValueError("agg_window 必须为正整数")
        with self.lock:
            request = {**self._selected_model(), "count": count, "task": self.config["task"],
                       "layout_seed": int(self.config["seed"]), "env_cfg": self.config["env_cfg"],
                       "temporal_agg_window": window}
            if self.review and self.review.selected and "checkpoint_stamp" not in self.review.meta:
                request.update({key: self.review.meta[key] for key in ("task", "env_cfg", "layout_seed")})
                request["layouts"] = list(dict.fromkeys(row["layout_id"] for row in self.review.selected.values()))
            return self._start("preview", request, self.output.parent / "previews")

    def handoff(self):
        with self.lock:
            if not self.review or not self.review.selected:
                raise ValueError("请先保存接手点")
            source = self.review.meta
            rows = list(self.review.selected.values())
            if "checkpoint_stamp" not in source or any(row["after_control_step"] is None for row in rows):
                raise ValueError("旧视频只有候选帧。请选择对应 checkpoint 测评、在新视频重新标记后再接手")
            request = {key: source[key] for key in ("task", "env_cfg", "layout_seed", "checkpoint", "checkpoint_stamp")}
            request.update(handoffs=rows, source=source["eval_run"])
            return self._start("handoff", request, self._corrections_root(self.review))

    def train(self, epochs, batches=None, use_current=True):
        if type(epochs) is not int or epochs < 1:
            raise ValueError("训练轮数必须为正整数")
        if batches is None:
            batches = []
        if type(batches) is not list or any(type(batch) is not str for batch in batches) or type(use_current) is not bool:
            raise ValueError("请选择专家数据批次")
        with self.lock:
            self._idle()
            corrections = self._training_corrections(set(batches), use_current)
            if not corrections:
                raise ValueError("请至少选择一批有成功纠正的专家数据")
            request = {**self._selected_model(), "epochs": epochs, "correction_files": list(corrections),
                       "correction_groups": corrections, "correction_batches": batches,
                       "use_current_corrections": use_current}
            return self._start("train", request, self.output.parent / "training")

    def _execute(self, request, spec, log, review_at_start):
        operation = request["mode"]
        directory = Path(request["directory"])
        try:
            sim_python = os.environ.get("SIM_PYTHON") or str(Path.home() / "miniconda3/envs/robodojo/bin/python")
            env = dict(os.environ, SIM_PYTHON=sim_python, PYTHONDONTWRITEBYTECODE="1")
            if operation == "train":
                env["CUDA_VISIBLE_DEVICES"] = str(self.config["policy_gpu"])
                env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT / "third_party")))
                command = [sim_python, "-u", "-m", "starter.handoffs", str(spec)]
            else:
                command = ["bash", "scripts/run_online_env.sh", "--config", "configs/act.yaml",
                           "--set", "env_launch=native", "--set", "layout_source=eval",
                           "--set", f"rollout_task={request['task']}", "--set", f"env_cfg={request['env_cfg']}",
                           "--set", f"seed={request['layout_seed']}", "--set", f"env_gpu={self.config['env_gpu']}",
                           "--set", "num_envs=1", "--set", f"handoff_request={spec}"]
            with log.open("x", encoding="utf-8") as handle:
                subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
            if operation == "preview":
                details = json.loads((directory / "_result.json").read_text())["details"]
                failed = sum(not item["success"] for item in details.values())
                review = self._open(directory) if failed else None
                with self.lock:
                    if self.review is review_at_start:
                        self.review = review
                    self.job.update(state="done", run=str(directory), failed=failed, count=len(details))
            elif operation == "handoff":
                details = json.loads((directory / "_handoff_result.json").read_text())
                with self.lock:
                    self.job.update(state="done", run=str(directory), count=len(details),
                                    success=sum(item["success"] for item in details))
            else:
                result = json.loads((directory / "_training_result.json").read_text())
                with self.lock:
                    self.job.update(state="done", run=str(directory), checkpoint=result["checkpoint"])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            with self.lock:
                self.job.update(state="error", error=str(exc))


def correction_clip(directory, episode, camera):
    return directory / f"episode_{episode:07d}_correction_{camera}.mp4"


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, content, kind, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == "/":
            self.send_bytes(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/episodes":
            self.send_json(self.server.workbench.data())
        elif path == "/choices":
            self.send_json(self.server.workbench.choices())
        else:
            workbench = self.server.workbench
            review = workbench.review
            run = parse_qs(url.query).get("run")
            if review and (not run or run == [review.meta["eval_run"]]):
                match = re.fullmatch(r"/video/(\d+)/(cam_\w+)", path)
                if match:
                    item = review.episodes.get(int(match[1]), {})
                    clip = item.get("clips", {}).get(match[2])
                    if clip:
                        self.send_video(clip)
                        return
                match = re.fullmatch(r"/handoff-video/(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d{6})/(\d+)/(cam_\w+)", path)
                if match and run and int(match[2]) in review.episodes and match[3] in CAMERAS:
                    directory = workbench._corrections_root(review) / match[1]
                    clip = correction_clip(directory, int(match[2]), match[3])
                    if clip.is_file():
                        self.send_video(clip)
                        return
            self.send_error(HTTPStatus.NOT_FOUND)

    def send_video(self, path):
        # Browser seeking uses byte ranges. Only serve the clips listed in the run.
        length = path.stat().st_size
        start, end = 0, length - 1
        header = self.headers.get("Range")
        if header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
            if match and match[1]:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            elif match and match[2]:
                start = max(0, length - int(match[2]))
            else:
                start = length
            if not 0 <= start <= end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{length}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        remaining = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT if header else HTTPStatus.OK)
        self.send_header("Accept-Ranges", "bytes")
        if header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(remaining))
        self.end_headers()
        try:
            with path.open("rb") as video:
                video.seek(start)
                while remaining:
                    block = video.read(min(remaining, 256 * 1024))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A browser seek cancels its previous download request.

    def do_POST(self):
        if self.path not in ("/selection", "/evaluate", "/configure", "/handoff", "/train"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                raise ValueError("Expected a selection as JSON")
            data = json.loads(self.rfile.read(length))
            workbench = self.server.workbench
            if self.path == "/configure":
                row = workbench.configure(data)
            elif self.path == "/evaluate":
                row = workbench.evaluate(data["count"], data.get("temporal_agg_window"))
            elif self.path == "/handoff":
                row = workbench.handoff()
            elif self.path == "/train":
                row = workbench.train(data["epochs"], data.get("correction_batches"),
                                      data.get("use_current_corrections", True))
            else:
                review = workbench.review
                if not review or data["eval_run"] != review.meta["eval_run"]:
                    raise ValueError("The evaluation changed. Reload before saving a selection.")
                row = review.select(data)
        except (KeyError, TypeError, ValueError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except OSError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self.send_json(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="open an existing evaluation timestamp directory")
    parser.add_argument("--checkpoint", type=Path, help="exact model checkpoint for this evaluation")
    parser.add_argument("--output", type=Path, required=True, help="JSON manifest to create or resume")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    if checkpoint and not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    try:
        review = Review(args.run.expanduser().resolve(), output, checkpoint) if args.run else None
        if not checkpoint and review and review.meta["checkpoint"]:
            checkpoint = Path(review.meta["checkpoint"])
        output.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.workbench = Workbench(review, checkpoint, output)
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Save handoffs to {output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
