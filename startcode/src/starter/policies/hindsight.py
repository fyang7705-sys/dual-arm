"""Future-goal replay for the online critic's auxiliary reach value."""

from itertools import chain
from math import dist, isfinite
from random import choice

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from starter.interfaces import BLOCK_LABELS
from starter.rewards.grasp import APPROACH_RADIUS, gripper_centers


REACH_RADIUS = 0.02  # meters
HORIZON = 8  # policy decisions


def reach_goals(info):
    goals = np.asarray(info.get("reach_goals"), dtype=float)
    if goals.shape != (len(BLOCK_LABELS), 3) or not np.isfinite(goals).all():
        raise ValueError("HER requires three finite block positions at reset. Update and restart the simulator.")
    return goals.tolist()


def relabel_episode(records, initial_proprio, goals, gamma):
    """Replay each valid transition with its desired and a future achieved goal."""
    positions = [tuple(center for center, _ in gripper_centers(initial_proprio))]
    durations = [0]
    for item in records:
        achieved = item.pop("reach_endpoint", None)
        if achieved is None:  # Exclude the decision that ended in invalid IK.
            break
        positions.append(tuple(center for center, _ in gripper_centers(achieved)))
        durations.append(durations[-1] + item["duration"])

    # ponytail: replay within a PPO update and use short Monte Carlo reach
    # targets, keeping only goal features and labels beside the rollout.
    for t, item in enumerate(records[:len(positions) - 1]):
        end = min(t + HORIZON, len(positions) - 1)
        samples = []
        for arm, start in enumerate(positions[t]):
            future = [positions[k][arm] for k in range(t + 1, end + 1)]
            desired = min(goals, key=lambda goal: dist(start, goal))
            candidates = [goal for goal in future if dist(start, goal) > REACH_RADIUS]
            goals_to_replay = [(desired, False)]
            if candidates:
                goals_to_replay.append((choice(candidates), True))
            for goal, relabeled in goals_to_replay:
                if dist(start, goal) <= REACH_RADIUS:
                    continue
                target = next((gamma ** (durations[k] - durations[t] - 1)
                               for k, position in enumerate(future, start=t + 1)
                               if dist(position, goal) <= REACH_RADIUS), 0.0)
                relative = tuple((g - p) / APPROACH_RADIUS for g, p in zip(goal, start))
                samples.append(((*relative, float(arm)), target, relabeled))
        item["her"] = samples


class HindsightCritic:
    def __init__(self, width, config, payload, device):
        self.coefficient = float(config.get("her_coef", 0.1))
        if not isfinite(self.coefficient) or self.coefficient < 0:
            raise ValueError("her_coef must be finite and nonnegative")
        self.head = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU(), nn.Linear(width, 1)).to(device)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=float(config.get("critic_lr", 1e-4)))
        if payload.get("hindsight") is not None:
            self.head.load_state_dict(payload["hindsight"]["head"])
            self.optimizer.load_state_dict(payload["hindsight"]["optimizer"])

    def state_dict(self):
        return {"head": self.head.state_dict(), "optimizer": self.optimizer.state_dict()}

    def update(self, rows, features, value_loss, critic, optimizer, max_grad_norm):
        samples = [(i, goal, target) for i, row in enumerate(rows) for goal, target, _ in row.get("her", ())]
        loss = features.new_zeros(())
        if samples:
            ids, goals, targets = zip(*samples)
            inputs = torch.cat((features[list(ids)], features.new_tensor(goals)), dim=-1)
            loss = binary_cross_entropy_with_logits(self.head(inputs).squeeze(-1), features.new_tensor(targets))
        optimizer.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        (value_loss + self.coefficient * loss).backward()
        nn.utils.clip_grad_norm_(chain(critic.parameters(), self.head.parameters()), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        self.optimizer.step()
        return float(loss.detach())


def relabeled_count(records):
    return sum(relabeled for row in records for _, _, relabeled in row.get("her", ()))
