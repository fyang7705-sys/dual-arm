"""Per-episode pickup milestones and bounded approach shaping for ARX X5."""

from math import dist, isfinite

from starter.interfaces import ARM_WIDTHS


GRASP_POINTS = (0, 30, 60, 100)
APPROACH_POINTS = 5
APPROACH_RADIUS = 0.15  # meters
LIFT_HEIGHT = 0.04
GRASP_RADIUS = 0.035
CLOSED_GRIPPER = 0.55  # normalized gripper command, zero is closed
X5_GRIPPER_OFFSET = 0.145


def _gripper_centers(proprio):
    # X5's link6 origin is behind the fingers. The asset's gripper_bias
    # is 0.145 m along local +X. Rotate that axis by the wxyz quaternion.
    arm_width = sum(ARM_WIDTHS[:2])
    for start in (0, arm_width):
        px, py, pz, w, x, y, z, opening = proprio[start:start + arm_width]
        yield (
            (px + X5_GRIPPER_OFFSET * (1 - 2 * (y * y + z * z)),
             py + X5_GRIPPER_OFFSET * (2 * (x * y + w * z)),
             pz + X5_GRIPPER_OFFSET * (2 * (x * z - w * y))),
            opening,
        )


class GraspReward:
    def __init__(self, blocks, proprio):
        self.initial_heights = [float(block[2]) for block in blocks]
        distances, _ = self._distances(blocks, proprio)
        self.closest = [min(APPROACH_RADIUS, *pair) for pair in zip(*distances)]
        self.grasped = set()
        self.previous_candidates = set()

    @staticmethod
    def _distances(blocks, proprio):
        centers, openings = zip(*_gripper_centers(proprio))
        return [[dist(center, block) for block in blocks] for center in centers], openings

    def step(self, blocks, proprio):
        distances, openings = self._distances(blocks, proprio)
        approach = 0.0
        for block, distance in enumerate(map(min, zip(*distances))):
            if block not in self.grasped:
                closest = min(self.closest[block], distance)
                approach += self.closest[block] - closest
                self.closest[block] = closest

        # ponytail: use a sustained lift near a closing gripper as a proxy;
        # add per-finger contact sensing if it proves too noisy in Isaac.
        candidates = set()
        for arm, opening in enumerate(openings):
            nearest = min(range(len(blocks)), key=distances[arm].__getitem__)
            if (opening <= CLOSED_GRIPPER and distances[arm][nearest] <= GRASP_RADIUS
                    and float(blocks[nearest][2]) - self.initial_heights[nearest] >= LIFT_HEIGHT):
                candidates.add((arm, nearest))
        previous_points = GRASP_POINTS[len(self.grasped)]
        self.grasped.update(block for _, block in candidates & self.previous_candidates)
        self.previous_candidates = candidates
        grasp_points = GRASP_POINTS[len(self.grasped)] - previous_points
        approach_points = APPROACH_POINTS * approach / (len(blocks) * APPROACH_RADIUS)
        return (grasp_points + approach_points) / GRASP_POINTS[-1]


def training_reward(info):
    if "training_reward" not in info:
        raise RuntimeError("Simulator did not provide training_reward. Restart it with the current project code.")
    reward = float(info["training_reward"])
    if not isfinite(reward):
        raise FloatingPointError("Simulator returned a non-finite training_reward")
    return reward
