"""Current-frame, mask-addressed RGB-D geometry for a caller-owned planner.

No CAD, object size, color rule, object truth, task policy, or pose history.
Depth is optical-axis Z in meters, registered to the rectified mask/RGB grid.
CV camera axes: x right, y down, z forward. camera_to_output maps these axes
into the explicitly named output frame. A selected region is NOT an object
center or a collision-free action target. See perception/README.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from numbers import Real
from typing import Literal
import time

import cv2
import numpy as np


Measurement = Literal['visible_surface', 'plane', 'opening']


@dataclass(frozen=True)
class RGBDObservation:
    frame_id: str
    camera_id: str
    timestamp_s: float
    depth_m: np.ndarray
    K: np.ndarray
    camera_to_output: np.ndarray
    output_frame: str
    rgb: np.ndarray | None = None


@dataclass(frozen=True)
class RegionSelection:
    entity_id: str
    region_id: str
    frame_id: str
    camera_id: str
    mask: np.ndarray
    # For opening: measured, coplanar rim pixels around the aperture. The caller
    # supplies their semantic identity. Aperture interior depth is never used.
    plane_support_mask: np.ndarray | None = None


@dataclass(frozen=True)
class LocalizationConfig:
    min_depth_m: float = .05
    max_depth_m: float = 5.
    min_points: int = 30
    min_valid_fraction: float = .5
    plane_threshold_m: float = .003
    min_plane_inlier_fraction: float = .8
    min_plane_span_m: float = .003
    max_fit_points: int = 4096
    ransac_trials: int = 256
    min_ray_plane_cosine: float = .15

    def __post_init__(self):
        for name in ('min_depth_m', 'max_depth_m', 'plane_threshold_m', 'min_plane_span_m'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.max_depth_m <= self.min_depth_m:
            raise ValueError('max_depth_m must exceed min_depth_m')
        for name in ('min_points', 'max_fit_points', 'ransac_trials'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 3:
                raise ValueError(f'{name} must be an integer >= 3')
        if self.max_fit_points < self.min_points:
            raise ValueError('max_fit_points must be >= min_points')
        for name in ('min_valid_fraction', 'min_plane_inlier_fraction', 'min_ray_plane_cosine'):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'{name} must lie in (0, 1]')


@dataclass
class LocalizationResult:
    entity_id: str
    region_id: str
    frame_id: str
    camera_id: str
    timestamp_s: float
    coordinate_frame: str
    measurement: str
    status: str = 'insufficient_observation'
    reason: str | None = None
    geometry: dict | None = None
    quality: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.

    def to_dict(self):
        # Geometry/quality contain only native scalars and lists. Strict JSON
        # serialization (allow_nan=False) is supported, including failure cases.
        return asdict(self)


class _NotObserved(Exception):
    pass


def _binary_mask(value, shape, name):
    mask = np.asarray(value)
    if mask.shape != shape or mask.dtype.kind not in 'bui':
        raise ValueError(f'{name} must be a binary mask on the depth pixel grid')
    if not np.isin(mask, [0, 1, 255]).all():
        raise ValueError(f'{name} must contain only 0/1 or 0/255, not instance labels')
    return mask.astype(bool)


def _clipped(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


class RGBDRegionLocalizer:
    def __init__(self, config: LocalizationConfig | None = None):
        self.config = config or LocalizationConfig()

    def _validate(self, obs, selected):
        for obj, names in ((obs, ('frame_id', 'camera_id', 'output_frame')),
                           (selected, ('entity_id', 'region_id', 'frame_id', 'camera_id'))):
            for name in names:
                if not isinstance(getattr(obj, name), str) or not getattr(obj, name).strip():
                    raise ValueError(f'{name} must be a nonempty string')
        if (obs.frame_id, obs.camera_id) != (selected.frame_id, selected.camera_id):
            raise ValueError('selection and observation must refer to the same frame and camera')
        if (isinstance(obs.timestamp_s, bool) or not isinstance(obs.timestamp_s, Real)
                or not np.isfinite(obs.timestamp_s) or obs.timestamp_s < 0):
            raise ValueError('timestamp_s must be finite and nonnegative')
        depth = np.asarray(obs.depth_m, dtype=np.float64)
        if depth.ndim != 2 or min(depth.shape) < 3:
            raise ValueError('depth_m must be an H x W depth image')
        if obs.rgb is not None:
            rgb = np.asarray(obs.rgb)
            if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
                raise ValueError('optional rgb must be registered uint8 H x W x 3')
        K = np.asarray(obs.K, dtype=np.float64)
        if (K.shape != (3, 3) or not np.isfinite(K).all()
                or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(K[2], [0, 0, 1]) or abs(np.linalg.det(K)) < 1e-12):
            raise ValueError('K must be finite, invertible pinhole intrinsics with positive focal lengths')
        T = np.asarray(obs.camera_to_output, dtype=np.float64)
        if (T.shape != (4, 4) or not np.isfinite(T).all()
                or not np.allclose(T[3], [0, 0, 0, 1])):
            raise ValueError('camera_to_output must be a finite homogeneous transform')
        R = T[:3, :3]
        if (not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)
                or not np.isclose(np.linalg.det(R), 1, atol=1e-6, rtol=0)):
            raise ValueError('camera_to_output must contain a proper rotation, not scaling/reflection')
        mask = _binary_mask(selected.mask, depth.shape, 'mask')
        support = (None if selected.plane_support_mask is None else
                   _binary_mask(selected.plane_support_mask, depth.shape, 'plane_support_mask'))
        return depth, np.linalg.inv(K), T, mask, support

    def _points(self, depth, inverse_K, mask, quality, prefix):
        v, u = np.nonzero(mask)
        z = depth[v, u]
        good = np.isfinite(z) & (z >= self.config.min_depth_m) & (z <= self.config.max_depth_m)
        count = int(good.sum())
        fraction = float(count / max(len(z), 1))
        quality.update({f'{prefix}_pixels': len(z), f'{prefix}_valid_depth_points': count,
                        f'{prefix}_valid_depth_fraction': fraction})
        if count < self.config.min_points or fraction < self.config.min_valid_fraction:
            raise _NotObserved(f'insufficient_{prefix}_depth')
        pixels = np.c_[u[good], v[good], np.ones(count)]
        rays = pixels @ inverse_K.T
        rays /= rays[:, 2:3]
        return rays * z[good, None], pixels[:, :2]

    def _fit_plane(self, points, pixels, quality):
        cfg = self.config
        # A one-pixel image line with varying depths lies in a viewing plane;
        # 3-D rank alone could incorrectly accept that edge as a surface patch.
        if np.linalg.eigvalsh(np.cov(pixels.T))[0] < 1.:
            raise _NotObserved('plane_support_is_image_line')
        # Local fixed RNG: reproducible and no dependence on previous calls.
        rng = np.random.default_rng(20261020)
        fit = points
        if len(fit) > cfg.max_fit_points:
            fit = fit[rng.choice(len(fit), cfg.max_fit_points, replace=False)]
        triples = fit[rng.integers(0, len(fit), (cfg.ransac_trials, 3))]
        normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 1e-10
        if not valid.any():
            raise _NotObserved('degenerate_plane_support')
        normals = normals[valid] / lengths[valid, None]
        offsets = -np.sum(normals * triples[valid, 0], axis=1)
        distance = np.abs(fit @ normals.T + offsets)
        best = np.argmax(np.sum(distance <= cfg.plane_threshold_m, axis=0))
        normal, offset = normals[best], offsets[best]
        for _ in range(3):
            inside = np.abs(fit @ normal + offset) <= cfg.plane_threshold_m
            if inside.sum() < cfg.min_points:
                raise _NotObserved('insufficient_plane_inliers')
            center = fit[inside].mean(axis=0)
            eigenvalues, vectors = np.linalg.eigh(np.cov((fit[inside] - center).T))
            if np.sqrt(max(eigenvalues[1], 0)) < cfg.min_plane_span_m:
                raise _NotObserved('plane_support_is_too_narrow')
            normal = vectors[:, 0]
            offset = -normal @ center
        errors = np.abs(points @ normal + offset)
        inside = errors <= cfg.plane_threshold_m
        fraction = float(inside.mean())
        quality.update(plane_inlier_fraction=fraction, plane_inlier_points=int(inside.sum()))
        if inside.sum() < cfg.min_points or fraction < cfg.min_plane_inlier_fraction:
            raise _NotObserved('support_does_not_describe_one_plane')
        if np.linalg.eigvalsh(np.cov(pixels[inside].T))[0] < 1.:
            raise _NotObserved('plane_inliers_are_image_line')
        # Choose a reproducible normal facing the observing camera. This is a
        # measured surface normal, not an object's semantic up axis or full pose.
        if normal @ points[inside].mean(axis=0) > 0:
            normal, offset = -normal, -offset
        quality.update(plane_inlier_rmse_m=float(np.sqrt(np.mean(errors[inside] ** 2))),
                       plane_inlier_residual_p95_m=float(np.percentile(errors[inside], 95)),
                       ransac_fit_points=len(fit))
        return normal, float(offset), inside

    def _opening(self, mask, points, pixels, inverse_K, T, quality):
        if _clipped(mask):
            raise _NotObserved('opening_region_is_image_clipped')
        contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP,
                                               cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1 or hierarchy is None:
            raise _NotObserved('opening_requires_one_complete_region_without_holes')
        contour = contours[0]
        if cv2.contourArea(contour) < 4:
            raise _NotObserved('opening_region_is_too_small')
        normal, offset, inside = self._fit_plane(points, pixels, quality)
        hull = cv2.convexHull(pixels[inside].astype(np.float32))
        # Refuse to extrapolate a whole opening plane from one visible edge.
        if any(cv2.pointPolygonTest(hull, tuple(map(float, p)), True) < -1.
               for p in contour[:, 0]):
            raise _NotObserved('rim_support_does_not_surround_opening')
        boundary_uv = cv2.approxPolyDP(contour, .5, True)[:, 0].astype(float)
        if len(boundary_uv) < 3:
            raise _NotObserved('opening_has_degenerate_boundary')
        rays = np.c_[boundary_uv, np.ones(len(boundary_uv))] @ inverse_K.T
        rays /= rays[:, 2:3]
        denominator = rays @ normal
        cosines = np.abs(denominator) / np.linalg.norm(rays, axis=1)
        if cosines.min() < self.config.min_ray_plane_cosine:
            raise _NotObserved('opening_plane_is_too_grazing')
        z = -offset / denominator
        if (not np.isfinite(z).all() or np.any(z < self.config.min_depth_m)
                or np.any(z > self.config.max_depth_m)):
            raise _NotObserved('opening_intersection_outside_depth_range')
        boundary_camera = rays * z[:, None]
        # Polygon area centroid in the fitted plane, not the mean of its vertices.
        origin = boundary_camera[0]
        x = boundary_camera[1] - origin
        x /= np.linalg.norm(x)
        y = np.cross(normal, x)
        xy = np.c_[(boundary_camera - origin) @ x, (boundary_camera - origin) @ y]
        following = np.roll(xy, -1, axis=0)
        cross = xy[:, 0] * following[:, 1] - following[:, 0] * xy[:, 1]
        twice_area = cross.sum()
        if abs(twice_area) < 1e-10:
            raise _NotObserved('opening_has_degenerate_area')
        center_xy = np.sum((xy + following) * cross[:, None], axis=0) / (3 * twice_area)
        center = origin + center_xy[0] * x + center_xy[1] * y
        boundary = boundary_camera @ T[:3, :3].T + T[:3, 3]
        quality.update(min_ray_plane_cosine=float(cosines.min()),
                       boundary_vertices=len(boundary), aperture_depth_used=False)
        return {'kind': 'planar_region', 'center_definition': 'area_centroid_of_selected_planar_region',
                'center_m': (T[:3, :3] @ center + T[:3, 3]).tolist(),
                'boundary_m': boundary.tolist(), 'area_m2': float(abs(twice_area) / 2),
                'normal': (T[:3, :3] @ normal).tolist(),
                'plane_offset_m': float(offset - (T[:3, :3] @ normal) @ T[:3, 3])}

    def estimate(self, observation: RGBDObservation, selection: RegionSelection,
                 measurement: Measurement = 'visible_surface') -> LocalizationResult:
        """Malformed contracts raise ValueError; missing geometry returns a failure result.

        'opening' needs an aperture mask AND a coplanar rim-support mask. It does
        not discover which object is a box or which of its parts is the opening.
        No commands are sent to a planner, executor, simulator, or robot.
        """
        started = time.perf_counter()
        if measurement not in ('visible_surface', 'plane', 'opening'):
            raise ValueError('measurement must be visible_surface, plane, or opening')
        depth, inverse_K, T, mask, support = self._validate(observation, selection)
        if measurement != 'opening' and support is not None:
            raise ValueError('plane_support_mask is only used for opening measurements')
        result = LocalizationResult(selection.entity_id, selection.region_id, observation.frame_id,
                                    observation.camera_id, float(observation.timestamp_s),
                                    observation.output_frame, measurement)
        result.quality.update(absolute_accuracy_bound_m=None, uncertainty_calibrated=False,
                              selected_pixels=int(mask.sum()), selected_mask_clipped=_clipped(mask))
        result.warnings.append('Depth, calibration, segmentation and synchronization errors are not calibrated here.')
        try:
            if mask.sum() < self.config.min_points:
                raise _NotObserved('selected_region_is_empty_or_too_small')
            if measurement == 'opening':
                if support is None:
                    raise _NotObserved('opening_requires_coplanar_rim_support_mask')
                if np.any(support & mask):
                    raise _NotObserved('rim_support_overlaps_opening_interior')
                points, pixels = self._points(depth, inverse_K, support, result.quality, 'support')
                geometry = self._opening(mask, points, pixels, inverse_K, T, result.quality)
                result.warnings.append('Selected planar region is not a verified free space or safe placement target.')
            else:
                points, pixels = self._points(depth, inverse_K, mask, result.quality, 'selected')
                if measurement == 'plane':
                    normal, offset, inside = self._fit_plane(points, pixels, result.quality)
                    points = points[inside]
                    normal_out = T[:3, :3] @ normal
                    geometry = {'kind': 'observed_plane_patch', 'normal': normal_out.tolist(),
                                'plane_offset_m': float(offset - normal_out @ T[:3, 3])}
                else:
                    geometry = {'kind': 'visible_surface_statistics'}
                world = points @ T[:3, :3].T + T[:3, 3]
                geometry.update(center_m=world.mean(axis=0).tolist(),
                                center_definition='mean_of_selected_valid_surface_samples',
                                observed_bounds_m=np.percentile(world, [1, 99], axis=0).tolist(),
                                bounds_definition='coordinatewise_1_99_percentiles_of_observed_points')
                result.warnings.append('Surface sample center and observed bounds are not full-object geometry.')
                if _clipped(mask):
                    result.warnings.append('Selected surface is clipped by the image boundary.')
            result.geometry, result.status = geometry, 'ok'
        except _NotObserved as exc:
            result.reason = str(exc)
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        return result
