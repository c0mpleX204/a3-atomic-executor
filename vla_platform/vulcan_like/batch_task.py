"""Task layout and simulator-only physical acceptance for batch packing."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tray:
    floor: np.ndarray
    axes: np.ndarray


class BatchTask:
    def __init__(self, env):
        self.env = env
        self.scenario = getattr(env, 'scenario', None)
        self.bodies = (env._target_bin_body,)
        if self.scenario == 'two-boxes':
            self.bodies += (env._spare_body,)
        self.xs, self.ys = (np.unique(axis) for axis in np.asarray(env.TARGET_SLOTS_LOCAL).T)
        self.columns = len(self.xs)
        self.rows = len(self.ys)
        self.quotas = ((env.box_quota,) * 2 if len(self.bodies) == 2 else (self.columns * self.rows,))
        self.goal = env.goal_count if self.scenario else self.quotas[0]
        self.floor_z = env.config.cookie_transfer.target_floor_z_m + env.config.cookie_transfer.bin_wall_thickness_m / 2

    def tray(self, box):
        body = self.bodies[box]
        axes = self.env.data.xmat[body].reshape(3, 3).copy()
        return Tray(self.env.data.xpos[body] + self.floor_z * axes[:, 2], axes)

    def packed_by_box(self):
        env = self.env
        if self.scenario:
            return tuple(tuple(i for i in np.flatnonzero(env._active).tolist() if env._inside_bin(i, body))
                         for body in self.bodies)
        return (tuple(i for i in range(len(env._cookie_bodies)) if env.privileged_cookie_in_target(i)),)

    def column_of(self, index, box):
        tray = self.tray(box)
        pos = self.env.data.xpos[self.env._cookie_bodies[index]]
        x = (pos - tray.floor) @ tray.axes[:, 0]
        return box * self.columns + int(np.argmin(np.abs(self.xs - x)))

    def counts(self, packed_by_box):
        if not self.scenario:
            indices = set(packed_by_box[0])
            return self.env.target_column_counts(tuple(i in indices for i in range(len(self.env._cookie_bodies))))
        counts = [0] * (len(self.bodies) * self.columns)
        for box, packed in enumerate(packed_by_box):
            for index in packed:
                counts[self.column_of(index, box)] += 1
        return tuple(counts)

    def initial_rows(self):
        occupied = [set() for _ in range(len(self.bodies) * self.columns)]
        for box, packed in enumerate(self.packed_by_box()):
            tray = self.tray(box)
            for i in packed:
                y = (self.env.data.xpos[self.env._cookie_bodies[i]] - tray.floor) @ tray.axes[:, 1]
                occupied[self.column_of(i, box)].add(int(np.argmin(np.abs(self.ys - y))))
        return tuple(map(frozenset, occupied))

    @property
    def hold(self):
        return self.env._scenario_hold_count if self.scenario else self.env.success_hold_count

    def official_metrics(self):
        if not self.scenario:
            return {}
        env = self.env
        original = env._target_bin_body
        slots, walls = [], []
        try:
            for body, ids in zip(self.bodies, self.packed_by_box(), strict=True):
                env._target_bin_body = body
                packed = set(ids)
                mask = tuple(i in packed for i in range(len(env._cookie_bodies)))
                slots.append(list(map(int, env._target_slot_occupancy(mask))))
                walls.append(bool(env._collection_touches_all_walls(
                    mask, env.TARGET_CENTER, env.TARGET_INNER_HALF_SIZE, is_target=True)))
        finally:
            env._target_bin_body = original
        return dict(env._scenario_metrics(), target_slot_occupancy_by_box=slots,
                    target_touches_all_walls_by_box=walls, success_hold_count=self.hold,
                    required_success_hold_steps=env.task_config.success_hold_steps,
                    success=self.hold >= env.task_config.success_hold_steps)
