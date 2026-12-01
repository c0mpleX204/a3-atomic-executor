"""Find visible object surfaces and separations in a calibrated container.

The scene input describes the container, cameras, and depth. Instance shape,
class, dimensions, spacing, and expected count are never supplied.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .region_localization import RGBDObservation


@dataclass(frozen=True)
class BoxInterior:
    floor: np.ndarray
    axes: np.ndarray
    half_size_m: np.ndarray
    max_height_m: float


@dataclass
class _Surface:
    camera_ids: set[str]
    points: np.ndarray


def _surfaces(frame: RGBDObservation, box, *, floor_clearance_m, min_samples, min_surface_area_m2):
    depth = frame.depth_m
    camera_to_world = frame.camera_to_output
    corners = np.array([[x, y, z] for x in (-box.half_size_m[0], box.half_size_m[0])
                        for y in (-box.half_size_m[1], box.half_size_m[1])
                        for z in (0., box.max_height_m)])
    world_corners = corners @ box.axes.T + box.floor
    camera_corners = (world_corners - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    if np.all(camera_corners[:, 2] <= 0):
        return [], np.empty((0, 2))
    left, top = 0, 0
    right, bottom = depth.shape[::-1]
    if np.all(camera_corners[:, 2] > 0):
        projected = camera_corners @ frame.K.T
        uv = projected[:, :2] / projected[:, 2, None]
        left, top = np.maximum(0, np.floor(uv.min(axis=0)).astype(int))
        right, bottom = np.minimum(depth.shape[::-1], np.ceil(uv.max(axis=0)).astype(int) + 1)
    if right - left < 3 or bottom - top < 3:
        return [], np.empty((0, 2))

    depth = depth[top:bottom, left:right]
    y, x = np.mgrid[top:bottom, left:right]
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(frame.K).T
    xyz = rays * depth[..., None] @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]
    local = (xyz - box.floor) @ box.axes
    inside = np.all(np.abs(local[..., :2]) < box.half_size_m, axis=-1)
    floor = inside & (np.abs(local[..., 2]) <= floor_clearance_m)
    foreground = inside & (local[..., 2] > floor_clearance_m) & (local[..., 2] < box.max_height_m)
    # Keep near-horizontal patches, so side walls and bevels do not connect
    # adjacent top surfaces in the image graph.
    du = local[1:-1, 2:] - local[1:-1, :-2]
    dv = local[2:, 1:-1] - local[:-2, 1:-1]
    normal = np.cross(du, dv)
    up = np.zeros(depth.shape, dtype=bool)
    up[1:-1, 1:-1] = np.abs(normal[..., 2]) > .985 * np.linalg.norm(normal, axis=-1)
    foreground &= up
    node_count = int(foreground.sum())
    if node_count == 0:
        return [], local[floor, :2]

    node = np.full(depth.shape, -1, dtype=int)
    node[foreground] = np.arange(node_count)
    pairs = []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        # Scale connectivity by the pixel footprint at the measured distance.
        step_m = 4 * np.maximum(depth[a], depth[b]) / min(frame.K[0, 0], frame.K[1, 1])
        connected = (node[a] >= 0) & (node[b] >= 0)
        connected &= np.linalg.norm(local[a] - local[b], axis=-1) <= step_m
        pairs.append((node[a][connected], node[b][connected]))
    i, j = (np.concatenate(nodes) for nodes in zip(*pairs, strict=True))
    graph = coo_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(node_count, node_count))
    _, labels = connected_components(graph, directed=False)
    points = local[foreground]
    instances = []
    for label in np.flatnonzero(np.bincount(labels) >= min_samples):
        patch = points[labels == label]
        outline = cv2.convexHull(patch[:, :2].astype(np.float32))
        if cv2.contourArea(outline) >= min_surface_area_m2:
            instances.append(_Surface({frame.camera_id}, patch))
    return instances, local[floor, :2]


def _common_support(a, b, tolerance_m):
    distances_ab = cKDTree(b[:, :2]).query(a[:, :2])[0]
    distances_ba = cKDTree(a[:, :2]).query(b[:, :2])[0]
    return min(np.mean(distances_ab <= tolerance_m), np.mean(distances_ba <= tolerance_m))


def _floor_coverage(points, half_size, cell_m=.002):
    shape = np.ceil(2 * half_size / cell_m).astype(int)
    cells = np.floor((points + half_size) / cell_m).astype(int)
    return len(np.unique(cells, axis=0)) / int(np.prod(shape))


def _facing_boundaries(surfaces, nearby_m):
    """Trace the midpoint between facing top edges of consecutive detections."""
    boundaries = []
    for index, (a, b) in enumerate(zip(surfaces, surfaces[1:])):
        a_low, a_high = np.quantile(a.points[:, 0], [.02, .98])
        b_low, b_high = np.quantile(b.points[:, 0], [.02, .98])
        start, end = max(a_low, b_low), min(a_high, b_high)
        overlap = end - start
        if overlap < .5 * min(a_high - a_low, b_high - b_low) or overlap <= 0:
            continue
        x_values = np.linspace(start, end, 17)
        radius = overlap / 16
        points, widths = [], []
        for x in x_values:
            left = a.points[np.abs(a.points[:, 0] - x) <= radius]
            right = b.points[np.abs(b.points[:, 0] - x) <= radius]
            if len(left) < 3 or len(right) < 3:
                continue
            y0 = float(np.quantile(left[:, 1], .95))
            y1 = float(np.quantile(right[:, 1], .05))
            if not 0 < y1 - y0 <= nearby_m:
                continue
            z = (np.median(left[:, 2]) + np.median(right[:, 2])) / 2
            points.append([float(x), (y0 + y1) / 2, float(z)])
            widths.append(y1 - y0)
        if len(points) >= 12:
            boundaries.append({'between': [index, index + 1], 'line_box_m': points,
                               'visible_top_edge_separation_m': float(np.median(widths))})
    return boundaries


def measure_box_instances(frames, box, *, floor_clearance_m=.002, min_samples=24,
                          min_surface_area_m2=.000020, association_m=.001, nearby_m=.012,
                          ordered_strip=False, include_separations=True):
    """Return visible surface locations and close neighboring surface edges.

    Each frame must use the same world coordinate system and scene state.
    The minimum visible patch area rejects slivers and incomplete samples.
    Edge-to-edge measurements describe visible surfaces only. Floor evidence
    records whether the gap midpoint has a nearby observed floor sample.
    With ordered_strip, the region contains one strip along the box y axis.
    This returns facing top-edge boundaries instead of all nearby pairs.
    """
    frames = tuple(frames)
    if not frames or any(frame.output_frame != 'world' for frame in frames):
        raise ValueError('provide calibrated RGB-D frames in a common world frame')
    surfaces, floors, ambiguous = [], [], 0
    for frame in frames:
        visible, floor = _surfaces(frame, box, floor_clearance_m=floor_clearance_m,
                                   min_samples=min_samples, min_surface_area_m2=min_surface_area_m2)
        floors.append(floor)
        if not surfaces:
            surfaces = visible
            continue
        support = np.array([[_common_support(a.points, b.points, association_m) for a in surfaces]
                            for b in visible]).reshape(len(visible), len(surfaces))
        matches = support >= .30
        for index, surface in enumerate(visible):
            candidates = np.flatnonzero(matches[index])
            if len(candidates) == 0:
                surfaces.append(surface)
            elif len(candidates) == 1 and matches[:, candidates[0]].sum() == 1:
                matched = surfaces[candidates[0]]
                matched.points = np.concatenate((matched.points, surface.points))
                matched.camera_ids.update(surface.camera_ids)
            else:
                ambiguous += 1
    floor_xy = np.concatenate(floors)
    if ordered_strip:
        surfaces.sort(key=lambda s: float(np.median(s.points[:, 1])))
    else:
        surfaces.sort(key=lambda s: tuple(np.mean(s.points[:, :2], axis=0)))
    instances = []
    for index, surface in enumerate(surfaces):
        low, high = np.quantile(surface.points, [.01, .99], axis=0)
        center = (low + high) / 2
        instances.append({'id': index, 'cameras': sorted(surface.camera_ids),
                          'visible_center_box_m': center.tolist(),
                          'visible_center_world_m': (center @ box.axes.T + box.floor).tolist(),
                          'bounds_box_m': [low.tolist(), high.tolist()]})
    result = {'evidence': 'visible_surfaces' if instances else 'no_supported_instances',
              'instances': instances, 'observed_floor_fraction': _floor_coverage(floor_xy, box.half_size_m),
              'ambiguous_associations': ambiguous,
              'frames': [(frame.camera_id, frame.frame_id) for frame in frames]}
    if ordered_strip:
        result['adjacent_boundaries'] = _facing_boundaries(surfaces, nearby_m)
        return result
    if not include_separations:
        return result

    floor_tree = cKDTree(floor_xy) if len(floor_xy) else None
    trees = [cKDTree(surface.points[:, :2]) for surface in surfaces]
    separations = []
    for (i, a), (j, b) in combinations(enumerate(surfaces), 2):
        distance, closest = trees[j].query(a.points[:, :2])
        k = int(np.argmin(distance))
        if distance[k] > nearby_m:
            continue
        first, second = a.points[k, :2], b.points[closest[k], :2]
        interior = np.linspace(first, second, 7)[1:-1]
        if any(np.any(tree.query(interior)[0] < association_m) for n, tree in enumerate(trees)
               if n not in (i, j)):
            continue
        middle = (first + second) / 2
        floor_seen = bool(floor_tree is not None and
                          floor_tree.query(middle)[0] <= min(association_m, distance[k] / 4))
        separations.append({'instances': [i, j], 'between_box_xy_m': [first.tolist(), second.tolist()],
                            'surface_separation_m': float(distance[k]), 'floor_seen': floor_seen})
    result['separations'] = separations
    return result


def attach_group_center(result, box, piece_ids):
    """Locate a selected contiguous group from its measured surface envelope."""
    ids = tuple(sorted(set(piece_ids)))
    if not ids or ids[0] < 0:
        raise ValueError('select one or more nonnegative piece IDs')
    if ids != tuple(range(ids[0], ids[-1] + 1)):
        raise ValueError('select consecutive pieces in one strip')
    if ids[-1] >= len(result['instances']):
        return None
    links = {tuple(boundary['between']) for boundary in result['adjacent_boundaries']}
    if any(pair not in links for pair in zip(ids, ids[1:])):
        return None
    bounds = np.array([result['instances'][index]['bounds_box_m'] for index in ids])
    center = (bounds[:, 0].min(axis=0) + bounds[:, 1].max(axis=0)) / 2
    return {'pieces': list(ids), 'center_box_m': center.tolist(),
            'center_world_m': (center @ box.axes.T + box.floor).tolist()}


def draw_strip_instances(frame, box, result, group=None):
    """Mark visible piece centers and their inferred boundaries in the RGB image."""
    if frame.rgb is None:
        raise ValueError('an RGB frame is required for the overlay')
    image = frame.rgb.copy()
    transform = frame.camera_to_output

    def pixels(points):
        world = np.atleast_2d(points) @ box.axes.T + box.floor
        camera = (world - transform[:3, 3]) @ transform[:3, :3]
        if np.any(camera[:, 2] <= 0):
            return None
        uv = (camera @ frame.K.T)[:, :2] / camera[:, 2:3]
        return np.rint(uv).astype(np.int32)

    for boundary in result['adjacent_boundaries']:
        line = pixels(boundary['line_box_m'])
        if line is not None:
            cv2.polylines(image, [line], False, (40, 230, 250), 2, cv2.LINE_AA)
    for instance in result['instances']:
        position = pixels(instance['visible_center_box_m'])
        if position is None:
            continue
        x, y = position[0]
        cv2.circle(image, (x, y), 4, (70, 255, 105), -1, cv2.LINE_AA)
        cv2.putText(image, str(instance['id']), (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (70, 255, 105), 1, cv2.LINE_AA)
    if group is not None:
        position = pixels(group['center_box_m'])
        if position is not None:
            cv2.drawMarker(image, tuple(position[0]), (250, 45, 210), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    return image
