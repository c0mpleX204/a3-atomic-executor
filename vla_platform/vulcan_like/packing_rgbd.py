"""RGB-D geometry for the visual batch Executor.

Uses the A3 adaptive top-surface cookie detector and the atomic executor's
depth-plane/min-area-rectangle tray fit, adapted to both known A3 tray sizes.
The provider accepts calibrated frames and static dimensions only.
"""
from collections import Counter
from itertools import product

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.a3_rgbd import backproject_world
from perception.adaptive_cookie_rgbd import AdaptiveCookieRGBD
from perception.box_instances import BoxInterior, measure_box_instances

from .batch_task import Tray
from .constraints import Rejected, UP
from .hover_evidence import project_pixel


def normalized_pixel(frame, point):
    pixel = project_pixel(frame, point)
    if pixel is None:
        raise Rejected('query_point_outside_camera')
    return np.asarray(pixel) * 1000 / (np.asarray(frame.rgb.shape[1::-1]) - 1)


def tray_proposals(frame, world, outer_size):
    image = frame.rgb.astype(np.int16)
    depth_valid = np.isfinite(world).all(axis=2)
    neutral = depth_valid & ((image.max(axis=2) - image.min(axis=2) < 35) & (image.min(axis=2) > 65))
    levels = np.zeros(neutral.shape, dtype=np.int32)
    levels[neutral] = np.rint(world[..., 2][neutral] / .0005).astype(np.int32)
    proposals = []
    expected_long, expected_short = sorted(outer_size, reverse=True)
    for level, hits in Counter(levels[neutral]).most_common():
        if hits < 150:
            break
        rim_mask = (levels == level).astype(np.uint8)
        # Bridge perspective sampling gaps between the four planar rim strips.
        joined = cv2.dilate(rim_mask, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for label in range(1, len(stats)):
            if stats[label, cv2.CC_STAT_AREA] < 150:
                continue
            rim = world[(labels == label) & (rim_mask != 0)]
            if len(rim) < 130:
                continue
            xy, sides, angle = cv2.minAreaRect(rim[:, :2].astype(np.float32))
            long_size, short_size = max(sides), min(sides)
            if abs(long_size - expected_long) > .015 or abs(short_size - expected_short) > .012:
                continue
            yaw = np.deg2rad(angle + (90 if sides[1] > sides[0] else 0))
            long = np.array([np.cos(yaw), np.sin(yaw), 0.])
            if long[0] < 0:
                long *= -1
            short = np.cross(UP, long)
            below = (neutral & (level - levels >= 16) & (level - levels <= 75)
                     & (np.abs((world[..., :2] - xy) @ long[:2]) < long_size * .42)
                     & (np.abs((world[..., :2] - xy) @ short[:2]) < short_size * .42))
            floor_levels = Counter(levels[below])
            if not floor_levels:
                continue
            lower, floor_hits = floor_levels.most_common(1)[0]
            if floor_hits < 85:
                continue
            floor = np.r_[xy, np.median(world[..., 2][below & (levels == lower)])]
            error = abs(long_size - expected_long) + abs(short_size - expected_short)
            proposals.append((error, Tray(floor, np.column_stack((long, short, UP)))))
    chosen = []
    for _, tray in sorted(proposals, key=lambda item: item[0]):
        if all(np.linalg.norm(tray.floor[:2] - other.floor[:2]) > .032 for other in chosen):
            chosen.append(tray)
    return chosen


class RGBDPackingGeometry:
    def __init__(self, *, size, outer_size, wall_thickness_m, xs, ys, quotas):
        self.size = np.asarray(size)
        self.outer_size = np.asarray(outer_size)
        self.inner_half_size = np.sort(self.outer_size)[::-1] / 2 - wall_thickness_m - .0005
        self.xs, self.ys, self.quotas = np.asarray(xs), np.asarray(ys), quotas
        self.detector = AdaptiveCookieRGBD(full_size_m=size)
        self.trays = ()

    def initialize(self, frame, *, measure_initial=True):
        world = backproject_world(frame)
        trays = tray_proposals(frame, world, self.outer_size)
        if len(trays) != len(self.quotas):
            raise Rejected(f'rgbd_target_tray_count: measured {len(trays)}, expected {len(self.quotas)}')
        # The target fixtures stay fixed throughout one rollout. Retain the
        # initial measured poses when a filled tray hides its floor.
        self.trays = tuple(sorted(trays, key=lambda tray: -tray.floor[0]))
        if not measure_initial:
            return None
        mask = self.detector.estimate(frame.rgb, frame.depth_m, frame.K, frame.camera_to_output,
                                      detail='coarse').mask
        points = world[mask]
        occupied = []
        for tray in self.trays:
            local = (points - tray.floor) @ tray.axes
            top = np.abs(local[:, 2] - self.size[2]) < .003
            for x in self.xs:
                in_strip = top & (np.abs(local[:, 0] - x) < self.size[0] * .36)
                occupied.append(frozenset(
                    i for i, y in enumerate(self.ys)
                    if np.count_nonzero(in_strip & (np.abs(local[:, 1] - y) < self.size[1] * .43)) >= 12))
        return tuple(occupied)

    def observe_targets(self, frames, slot_tolerance):
        """Measure visible pieces in every calibrated target box."""
        slots = np.asarray(list(product(self.xs, self.ys)))
        observations = []
        for box_id, tray in enumerate(self.trays):
            box = BoxInterior(tray.floor, tray.axes, self.inner_half_size, .08)
            result = measure_box_instances(frames, box, include_separations=False)
            centers = np.asarray([piece['visible_center_box_m'] for piece in result['instances']]).reshape(-1, 3)
            distances = np.abs(centers[:, None, :2] - slots) / slot_tolerance
            eligible = np.all(distances <= 1., axis=2)
            indices, matches = linear_sum_assignment(
                np.where(eligible, np.linalg.norm(distances, axis=2), 1e6))
            occupied = [[] for _ in self.xs]
            assigned = matches[eligible[indices, matches]]
            for slot in sorted(map(int, assigned)):
                column, row = divmod(slot, len(self.ys))
                occupied[column].append(row)
            observations.append({
                'box': box_id, 'centers_box_m': centers.tolist(), 'occupied_rows': occupied,
                'unassigned': len(centers) - len(assigned),
                'ambiguous_associations': result['ambiguous_associations'],
                'observed_floor_fraction': result['observed_floor_fraction'], 'frames': result['frames'],
            })
        return observations

    def source_candidates(self, frame, hint, count):
        """Group measured poses by strip and split at observed internal gaps."""
        h, w = frame.rgb.shape[:2]
        radius = np.array([240, 180])
        roi = np.rint(np.clip(np.r_[hint - radius, hint + radius], 0, 1000)
                      * [w - 1, h - 1, w - 1, h - 1] / 1000).astype(int)
        observed = self.detector.estimate(frame.rgb, frame.depth_m, frame.K, frame.camera_to_output, roi=roi)
        if not observed.poses_world:
            return []
        poses = np.asarray(observed.poses_world)
        centers = poses[:, :3, 3]
        long = np.median(poses[:, :3, 0], axis=0)
        long[2] = 0.
        long /= np.linalg.norm(long)
        jaw = np.cross(UP, long)
        strips = []
        for i in np.argsort(centers @ long):
            if strips and (centers[i] - centers[strips[-1][0]]) @ long < .010:
                strips[-1].append(i)
            else:
                strips.append([i])
        candidates = []
        for strip in strips:
            ordered = np.asarray(sorted(strip, key=lambda i: centers[i] @ jaw))
            gaps = np.diff(centers[ordered] @ jaw)
            cuts = np.flatnonzero((gaps > self.size[1] * 2.05) | (gaps < self.size[1] * .7)) + 1
            for segment in np.split(ordered, cuts):
                if len(segment) < count:
                    continue
                for group in (segment[:count], segment[::-1][:count]):
                    anchor = normalized_pixel(frame, centers[group[0]] + UP * self.size[2] / 2)
                    distance = float(np.linalg.norm(anchor - hint))
                    if distance <= 115:
                        candidates.append(({
                            'anchor_pixel_1000': np.round(anchor, 2).tolist(),
                            'pixel_distance_to_hint': round(distance, 2),
                            'observed_cookies': count,
                        }, poses[group]))
        candidates.sort(key=lambda item: item[0]['pixel_distance_to_hint'])
        return candidates[:3]
