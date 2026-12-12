"""Offline BC training, episode validation, EMA, optimizer resume and logs."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from starter.data.demos import ChunkDataset, normalization_stats, split_episode_files, split_episodes
from starter.interfaces import ACTION_DIM
from starter.policies.runtime import (FORMAT, append_metrics, build_model, clone_state, load_payload,
                                      model_config, pick_device, restore_rng, rng_state, run_directory,
                                      save_checkpoint, seed_everything)


def training_split(config, saved_split=None):
    train_files, val_files = split_episodes(config)
    correction_val = []
    corrections = list(dict.fromkeys(Path(name).resolve() for name in (config.get("correction_files") or [])))
    if corrections:
        if {path.resolve() for path in val_files}.intersection(corrections):
            raise ValueError("A correction file also appears in original validation")
        existing = {path.resolve() for path in train_files}
        corrections = [path for path in corrections if path not in existing]
        # Keep the split of older runs that used every correction for training.
        legacy = saved_split is not None and not set(saved_split["validation"]).intersection(map(str, corrections))
        groups = {}
        group_ids = config.get("correction_groups") or {}
        for path in sorted(corrections):
            groups.setdefault(group_ids.get(str(path), str(path)), []).append(path)
        if len(groups) >= 2 and not legacy:
            train_groups, val_groups = split_episode_files(groups, config)
            corrections = [path for group in train_groups for path in groups[group]]
            correction_val = [path for group in val_groups for path in groups[group]]
        train_files.extend(corrections)
    return train_files, val_files, correction_val


def train(kind, config):
    seed_everything(int(config.get("seed", 0)))
    device, cfg = pick_device(config), model_config(config)
    resume = load_payload(config["resume"]) if config.get("resume") else None
    warmstart = load_payload(config["init_checkpoint"]) if config.get("init_checkpoint") else None
    if warmstart and (resume or warmstart["kind"] != kind):
        raise ValueError("Warm start needs a checkpoint of the same kind and a new training run")
    if resume and (resume["kind"] != kind or resume["stage"] != "offline"):
        raise ValueError("Offline resume must match policy kind and stage")
    if resume:
        cfg = resume["model_config"]
    elif warmstart:
        cfg = warmstart["model_config"]
    train_files, val_files, correction_val = training_split(config, resume["split"] if resume else None)
    split = {"train": [str(p.resolve()) for p in train_files],
             "validation": [str(p.resolve()) for p in val_files + correction_val]}
    if resume and resume["split"] != split:
        raise ValueError("Resume requires the same train/validation files and split seed")
    source = resume or warmstart
    stats = source["stats"] if source else normalization_stats(train_files)
    dataset_options = {"obs_steps": cfg["n_obs_steps"] if kind == "diffusion" else None,
                       "camera_names": cfg["camera_names"] if kind == "act" else None}
    datasets = [ChunkDataset(paths, cfg["chunk"], cfg["image_size"], stats, **dataset_options)
                for paths in (train_files, val_files)]
    if correction_val:
        datasets.append(ChunkDataset(correction_val, cfg["chunk"], cfg["image_size"], stats,
                                     expert_only=True, **dataset_options))
    batch_size, workers = int(config.get("batch_size", 32)), int(config.get("workers", 0))
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    loaders = [DataLoader(dataset, batch_size=batch_size, shuffle=(index == 0), num_workers=workers,
                          pin_memory=device.type == "cuda") for index, dataset in enumerate(datasets)]
    model = build_model(kind, cfg).to(device)
    if warmstart:
        model.load_state_dict(warmstart.get("ema") or warmstart["model"])
    if kind == "act" and source is None and config.get("pretrained_backbone", True):
        model.initialize_pretrained_backbone()
    parameters = model.parameters()
    if kind == "act":
        parameters = [
            {"params": model.backbone.parameters(), "lr": float(config.get("backbone_lr", 1e-5))},
            {"params": [p for name, p in model.named_parameters() if not name.startswith("backbone.")]},
        ]
    optimizer = torch.optim.AdamW(parameters, lr=float(config.get("learning_rate", 1e-4)),
                                  weight_decay=float(config.get("weight_decay", 1e-4)))
    ema = copy.deepcopy(model).eval() if kind == "diffusion" else None
    start, best = 0, float("inf")
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if ema is not None:
            ema.load_state_dict(resume["ema"])
        start, best = int(resume["epoch"]) + 1, float(resume["best_validation"])
        restore_rng(resume.get("rng"))
    epochs = int(config.get("epochs", 100))
    if epochs <= start:
        raise ValueError("epochs must exceed completed resume epoch")
    directory = run_directory(config, kind, "offline")
    (directory / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    for epoch in range(start, epochs):
        totals = []
        for phase, loader in enumerate(loaders):
            model.train(phase == 0)
            evaluator = model if phase == 0 or ema is None else ema
            total, count = 0.0, 0
            with torch.set_grad_enabled(phase == 0):
                for batch in loader:
                    batch = {key: value.to(device) for key, value in batch.items()}
                    if kind == "act":
                        prediction, kl = evaluator(batch["image"], batch["state"],
                                                   batch["action"] if phase == 0 else None, batch["valid"])
                        error = (prediction - batch["action"]).abs().mean(-1)
                        reconstruction = (error * batch["valid"]).sum() / batch["valid"].sum().clamp_min(1)
                        loss = reconstruction + float(config.get("kl_weight", 0.01)) * kl
                    else:
                        loss = evaluator.training_loss(**batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite offline loss")
                    if phase == 0:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("max_grad_norm", 1.0)))
                        optimizer.step()
                        if ema is not None:
                            with torch.no_grad():
                                decay = float(config.get("ema_decay", 0.995))
                                for target, source in zip(ema.parameters(), model.parameters()):
                                    target.lerp_(source, 1 - decay)
                    total += float(loss.detach()) * len(batch["state"])
                    count += len(batch["state"])
            totals.append(total / count)
        validation_loss, validation_frames = totals[1], len(datasets[1])
        validation_details = {}
        if correction_val:
            correction_loss, correction_frames = totals[2], len(datasets[2])
            validation_details = {"validation_original_loss": validation_loss,
                                  "validation_correction_loss": correction_loss}
            validation_loss = (validation_loss * validation_frames + correction_loss * correction_frames) / (
                validation_frames + correction_frames)
            validation_frames += correction_frames
        improved = validation_loss < best
        best = min(best, validation_loss)
        payload = {"format": FORMAT, "kind": kind, "stage": "offline", "action_dim": ACTION_DIM,
                   "model_config": cfg, "stats": stats, "model": clone_state(model),
                   "ema": clone_state(ema) if ema is not None else None, "optimizer": optimizer.state_dict(),
                   "epoch": epoch, "best_validation": best, "config": config, "split": split, "rng": rng_state()}
        save_checkpoint(directory / "policy_last.ckpt", payload)
        if improved:
            save_checkpoint(directory / "policy_best.ckpt", payload)
        frequency = int(config.get("save_every", 10))
        if frequency > 0 and (epoch + 1) % frequency == 0:
            save_checkpoint(directory / f"policy_epoch_{epoch + 1}.ckpt", payload)
        append_metrics(directory, {"epoch": epoch + 1, "train_loss": totals[0], "validation_loss": validation_loss,
                                   "train_frames": len(datasets[0]), "validation_frames": validation_frames,
                                   **validation_details})
    print(f"[{kind}] checkpoint: {directory / 'policy_last.ckpt'}", flush=True)
    return directory / "policy_last.ckpt"
