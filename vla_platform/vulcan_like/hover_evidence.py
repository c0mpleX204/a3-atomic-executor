"""Calibrated hover evidence, derived from sensor calibration and robot FK.

This verifies geometry relative to a selected patch, not object identity,
the semantic target's true center, object motion, or collision freedom.
"""
from __future__ import annotations

import cv2
import numpy as np


def project_pixel(observation, world_point):
    point = np.asarray(world_point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError('Projection requires a finite world point')
    T = observation.camera_to_output
    camera_point = T[:3, :3].T @ (point - T[:3, 3])
    if camera_point[2] <= 0:
        return None
    pixel = observation.K @ camera_point
    return (pixel[:2] / pixel[2]).tolist()


def hover_evidence(before, after, measurement, execution, mask):
    if (before.output_frame != 'world' or after.output_frame != 'world' or
            measurement['coordinate_frame'] != 'world' or measurement['status'] != 'ok' or
            measurement['measurement'] != 'plane' or measurement['frame_id'] != before.frame_id or
            measurement['timestamp_s'] != before.timestamp_s):
        raise ValueError('Hover evidence requires a matching world-frame surface measurement')
    if (before.camera_id != after.camera_id or before.depth_m.shape != after.depth_m.shape or
            not np.allclose(before.K, after.K, rtol=0, atol=1e-8) or
            not np.allclose(before.camera_to_output, after.camera_to_output, rtol=0, atol=1e-8)):
        raise ValueError('Overlay requires an unchanged camera; reprojected mask support is not implemented')
    center = np.asarray(measurement['geometry']['center_m'], dtype=float)
    normal = np.asarray(measurement['geometry']['normal'], dtype=float)
    eef = np.asarray(execution['final_eef_pose'][:3], dtype=float)
    mask = np.asarray(mask)
    if (center.shape != (3,) or normal.shape != (3,) or eef.shape != (3,) or
            not np.isfinite(np.r_[center, normal, eef]).all() or abs(normal[2]) < .85 or
            mask.shape != before.depth_m.shape or not np.isin(mask, [0, 1, 255]).all()):
        raise ValueError('Invalid plane, robot pose or selected mask for hover evidence')
    # Intersection of the world-vertical line through the EEF with the measured
    # plane: image-vertical lines do not represent world vertical under an oblique camera.
    footprint = eef + [0, 0, float(normal @ (center - eef) / normal[2])]
    foot_pixel = project_pixel(after, footprint)
    inside = False
    if foot_pixel is not None:
        u, v = np.rint(foot_pixel).astype(int)
        inside = bool(0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u])
    return {'scope': 'FK and RGB-D geometry relative to the selected patch only',
            'semantic_target_verified': False, 'true_object_center_verified': False,
            'selected_surface_world_m': center.tolist(), 'eef_world_m': eef.tolist(),
            'vertical_footprint_world_m': footprint.tolist(),
            'world_vertical_axis': [0, 0, 1],
            'height_above_selected_plane_m': float(eef[2] - footprint[2]),
            'xy_error_to_selected_patch_center_m': float(np.linalg.norm(eef[:2] - center[:2])),
            'eef_pixel': project_pixel(after, eef),
            'selected_surface_pixel': project_pixel(after, center),
            'vertical_footprint_pixel': foot_pixel,
            'footprint_inside_selected_mask': inside,
            'caveat': 'Selected mask is from the before frame. Scene motion, segmentation correctness, '
                      'calibration error and FK error are not independently verified.'}


def annotated_evaluation_images(before, after, mask, evidence):
    def marker(image, point, color, text):
        if point is None:
            return
        uv = tuple(np.rint(point).astype(int))
        cv2.drawMarker(image, uv, color, cv2.MARKER_CROSS, 15, 2)
        cv2.putText(image, text, (uv[0] + 8, uv[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)

    images = []
    for stage, observation in [('BEFORE', before), ('AFTER', after)]:
        rgb = observation.rgb.copy()
        contours, _ = cv2.findContours((np.asarray(mask) > 0).astype(np.uint8),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (0, 255, 120), 2)
        marker(rgb, project_pixel(observation, evidence['selected_surface_world_m']),
               (0, 255, 120), 'selected patch')
        if stage == 'AFTER':
            eef, footprint = evidence['eef_pixel'], evidence['vertical_footprint_pixel']
            if eef is not None and footprint is not None:
                cv2.line(rgb, tuple(np.rint(eef).astype(int)), tuple(np.rint(footprint).astype(int)),
                         (255, 200, 0), 2)
            marker(rgb, footprint, (255, 200, 0), 'world-Z footprint')
            marker(rgb, eef, (255, 80, 200), 'EEF from FK')
        cv2.putText(rgb, stage + ' / geometry annotations are NOT semantic ground truth',
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
        images.append(rgb)
    return images
