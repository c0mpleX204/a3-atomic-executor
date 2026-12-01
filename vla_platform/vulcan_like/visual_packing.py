"""A visual Planner and a separately grounded Executor for the A3 packing task."""
from __future__ import annotations

import cv2
import mujoco
import numpy as np
from PIL import Image

from .agent import annotated_rgb
from .bailian import APIError
from .constraints import Rejected
from .hover_evidence import project_pixel
from .packing import Packing, PackingRoles


PLANNER_PROMPT = (
    'You are the visual Planner for the A3 two-column cookie box. Plan exactly one next grasp-and-place batch. '
    'The first image is the current angled view with a coordinate grid: x increases right, y increases down, '
    'both 0 to 1000. The second image is a current overhead view for judging rows and counts. Use coordinates '
    'from the FIRST image only. If present, the third image is the previous overhead view. '
    'Complete the task with as few successful grasps as possible. Any size from 1 to 10 consecutive cookies '
    'from one exposed source-strip end is allowed. For a 20-cookie task, aim for two grasps of 10 when '
    'feasible: prefer the largest feasible group that fills an available target span in one pinch. '
    'Smaller batches are appropriate when access or available space limits the size. If filling part of a '
    'strip, leave one uninterrupted free span. Use the recent action history to update your plan. '
    'Return JSON with count (integer 1 to 10), source_end_pixel_1000 ([x,y] on the outermost exposed cookie '
    'at the END of the intended source group, not on the middle of the group), target_center_pixel_1000 '
    '([x,y] in the center of the intended free segment of ONE target strip), and reason. '
    'Describe the chosen strips and end in the reason so the executor can confirm your intent. '
    'Do not output instance names, slot indices, a 3D pose or motor commands.'
)

EXECUTOR_PROMPT = (
    'You are the local Executor Agent. Ground the Planner instruction using read-only scene query results. '
    'The image marks the Planner pixel hints and nearby source ends and target spans. Each S marker is the '
    'outermost visible cookie of exactly count consecutive cookies. Each T marker is the center of an '
    'available destination span of that same length. Markers refer to the IDs in the query results. '
    'Choose a source and target that best match the Planner source end, target strip and intended placement. '
    'Prefer the closest visually consistent match. If the intent is ambiguous or none of the candidates match, '
    'return decision="uncertain" and explain. Otherwise return one flat JSON object with decision="execute", '
    'source_ref, target_ref, relation="pinch_and_lift", max_approach_tilt_deg (0 to 50), and reason. '
    'Use a permissive tilt bound up to 50 degrees for distant groups unless the visible geometry calls for '
    'a tighter limit. The solver computes all numeric poses and motions.'
)


def image_point(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) not in (int, float) or not 0 <= v <= 1000 for v in value)):
        raise Rejected('invalid_visual_plan_pixels')
    return np.array(value, dtype=float)


class VisualPackingRoles(PackingRoles):
    def _ask(self, role, system, context, *images):
        try:
            return super()._ask(role, system, context, *images)
        except APIError as exc:
            if str(exc) in ('Model must return one valid JSON object', 'Model output must be a JSON object',
                            'Incomplete model output; refusing to execute'):
                raise Rejected('invalid_model_json:' + role) from exc
            raise

    def choose_visually(self, context, *images):
        prompt = PLANNER_PROMPT
        if 'target_capacity' in context:
            prompt += (' The target_capacity table gives hard limits for the current state. Never select a '
                       'count above max_batch for the chosen box and column, even if more pieces are available.')
        return self._ask('visual_packing_planner', prompt, context, *images)

    def ground_visually(self, plan, options, image):
        return self._ask('visual_packing_executor', EXECUTOR_PROMPT,
                         {'planner_intent': plan, 'scene_query': options}, image)


class VisualPacking(Packing):
    def __init__(self, roles, solver, movie_frames, output, *, geometry=None, capture_geometry=None,
                 placement_verifier=None):
        self.geometry = geometry
        self.capture_geometry = capture_geometry
        initial_rows = None if geometry is None else geometry.initialize(
            solver.tools.sensor.capture(), measure_initial=placement_verifier is None)
        if placement_verifier is not None:
            initial_rows = placement_verifier.initial_rows(sum(solver.task.quotas) - solver.task.goal)
        super().__init__(roles, solver, movie_frames, output, initial_rows=initial_rows,
                         placement_verifier=placement_verifier)
        self._previous_overhead = None
        self._turn = 0
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._camera.lookat[:] = solver.env.config.cameras.workspace_target_m
        self._camera.distance = .47
        self._camera.azimuth = 0
        self._camera.elevation = -87

    def _inventory(self):
        if self.geometry is None:
            return super()._inventory()
        return self._destination_inventory(tuple(map(len, self.row_claims)), self.row_claims)

    def _target_capacity(self, inventory):
        columns = self.solver.task.columns
        return [{'box': item['column'] // columns, 'column_in_box': item['column'] % columns,
                 'max_batch': min(item['box_room'], max(map(len, item['free_runs']), default=0))}
                for item in inventory['target_columns']]

    def _plan(self, turn, frame, inventory, recent):
        self._turn = turn
        grid = annotated_rgb(frame)
        tools = self.solver.tools
        tools.renderer.update_scene(tools.data, camera=self._camera)
        overhead = tools.renderer.render().copy()
        views = {'angled_grid': f'planner-{turn:02d}-grid.png', 'overhead': f'planner-{turn:02d}-overhead.png'}
        Image.fromarray(grid).save(self.output / views['angled_grid'])
        Image.fromarray(overhead).save(self.output / views['overhead'])
        images = [grid, overhead]
        if self._previous_overhead is not None:
            view, image = self._previous_overhead
            views['previous_overhead'] = view
            images.append(image)
        self._previous_overhead = (views['overhead'], overhead)
        context = {'task': self.roles.instruction, 'recent_action_history': recent[-6:]}
        if self.placement_verifier is not None:
            context['target_capacity'] = self._target_capacity(inventory)
        self.log(kind='visual_planner_input', turn=turn, context=context, images=views)
        plan = self.roles.choose_visually(context, *images)
        self.log(kind='visual_planner_output', turn=turn, intent=plan)
        return plan

    def _project(self, frame, world):
        point = project_pixel(frame, world)
        if point is None:
            raise Rejected('query_point_outside_camera')
        scale = np.array([frame.rgb.shape[1] - 1, frame.rgb.shape[0] - 1])
        return np.asarray(point) * 1000 / scale

    def _source_options(self, frame, inventory, hint, count):
        tools = self.solver.tools
        rectangle = np.clip(np.r_[hint - 115, hint + 115], 0, 1000).tolist()
        visible = tools.list_objects_in_area(rectangle, limit=64)
        visible_by_name = {obj['object_name']: obj for obj in visible['objects']}
        options = []
        for strip in inventory['source_columns_low_world_x_first']:
            if len(strip) < count:
                continue
            for group in (strip[:count], strip[::-1][:count]):
                anchor = group[0]
                if anchor not in visible_by_name:
                    continue
                center, axes, half = self.solver.bounds(anchor)
                top = center + [0., 0., float(np.abs(axes[2]) @ half)]
                pixel = self._project(frame, top)
                distance = float(np.linalg.norm(pixel - hint))
                if distance <= 115:
                    options.append({'object_ids_in_order_from_exposed_end': group,
                                    'anchor_pixel_1000': np.round(pixel, 2).tolist(),
                                    'pixel_distance_to_hint': round(distance, 2)})
        options.sort(key=lambda x: x['pixel_distance_to_hint'])
        return [dict(option, ref=f'S{i}') for i, option in enumerate(options[:3], 1)]

    def _target_options(self, frame, inventory, hint, count):
        task = self.solver.task
        xs, ys = self.solver.slots()
        options = []
        for column in inventory['target_columns']:
            if count > column['box_room']:
                continue
            index = column['column']
            box, strip = divmod(index, task.columns)
            tray = task.tray(box) if self.geometry is None else self.geometry.trays[box]
            for span in column['free_runs']:
                for offset in range(len(span) - count + 1):
                    rows = span[offset:offset + count]
                    world = tray.floor + tray.axes @ [xs[strip], (ys[rows[0]] + ys[rows[-1]]) / 2, .004]
                    pixel = self._project(frame, world)
                    distance = float(np.linalg.norm(pixel - hint))
                    if distance <= 90:
                        options.append({'target_column': index, 'first_row': rows[0],
                                        'span_center_pixel_1000': np.round(pixel, 2).tolist(),
                                        'pixel_distance_to_hint': round(distance, 2),
                                        'contiguous_space_left_in_run': max(offset, len(span) - offset - count)})
        options.sort(key=lambda x: x['pixel_distance_to_hint'])
        return [dict(option, ref=f'T{i}') for i, option in enumerate(options[:4], 1)]

    @staticmethod
    def _grounding_image(frame, source_hint, target_hint, options):
        image = annotated_rgb(frame)
        h, w = image.shape[:2]
        for point, color in ((source_hint, (255, 236, 32)), (target_hint, (255, 150, 240))):
            x, y = np.rint(point * [(w - 1) / 1000, (h - 1) / 1000]).astype(int)
            cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 14, 2)
        for group, key, color in (('source_candidates', 'anchor_pixel_1000', (255, 236, 32)),
                                   ('target_candidates', 'span_center_pixel_1000', (255, 150, 240))):
            for item in options[group]:
                x, y = np.rint(np.asarray(item[key]) * [(w - 1) / 1000, (h - 1) / 1000]).astype(int)
                cv2.circle(image, (x, y), 3, color, -1)
                cv2.putText(image, item['ref'], (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1)
        return image

    def _ground(self, frame, plan, inventory):
        count = plan.get('count')
        if type(count) is not int or not 1 <= count <= 10:
            raise Rejected('invalid_visual_plan_count')
        if self.placement_verifier is not None:
            max_batch = max(option['max_batch'] for option in self._target_capacity(inventory))
            if count > max_batch:
                raise Rejected(f'target_batch_capacity:{max_batch}')
        source_hint = image_point(plan.get('source_end_pixel_1000'))
        target_hint = image_point(plan.get('target_center_pixel_1000'))
        targets = None
        if self.placement_verifier is not None:
            targets = self._target_options(frame, inventory, target_hint, count)
            if not targets:
                raise Rejected('no_contiguous_target_span_near_hint')
        measured = {}
        if self.geometry is None:
            sources = self._source_options(frame, inventory, source_hint, count)
        else:
            sources = []
            # The original RGB-D detector needs the denser front capture to
            # resolve individual pieces. It has the same viewpoint as frame.
            geometry_frame = self.capture_geometry()
            for i, (option, poses) in enumerate(self.geometry.source_candidates(geometry_frame, source_hint, count), 1):
                ref = f'S{i}'
                sources.append(dict(option, ref=ref))
                measured[ref] = poses
        if targets is None:
            targets = self._target_options(frame, inventory, target_hint, count)
        options = {'source_candidates': sources, 'target_candidates': targets}
        image = self._grounding_image(frame, source_hint, target_hint, options)
        image_name = f'executor-{self._turn:02d}-queries.png'
        Image.fromarray(image).save(self.output / image_name)
        self.log(kind='visual_executor_queries', turn=self._turn, options=options, image=image_name)
        if not options['source_candidates']:
            raise Rejected('no_visible_source_end_near_hint')
        if not options['target_candidates']:
            raise Rejected('no_contiguous_target_span_near_hint')
        if self.placement_verifier is not None and len(sources) == len(targets) == 1:
            answer = {'decision': 'execute', 'source_ref': sources[0]['ref'], 'target_ref': targets[0]['ref'],
                      'relation': 'pinch_and_lift', 'max_approach_tilt_deg': 50}
            self.log(kind='local_executor_selection', turn=self._turn, decision=answer)
        else:
            answer = self.roles.ground_visually(plan, options, image)
            self.log(kind='visual_executor_output', turn=self._turn, decision=answer)
        if answer.get('decision') != 'execute':
            raise Rejected('executor_could_not_ground_intent')
        source = next((c for c in options['source_candidates'] if c['ref'] == answer.get('source_ref')), None)
        target = next((c for c in options['target_candidates'] if c['ref'] == answer.get('target_ref')), None)
        if source is None or target is None:
            raise Rejected('executor_did_not_select_queried_candidates')
        poses = measured.get(source['ref'])
        group, tray = None, None
        if poses is None:
            names = source['object_ids_in_order_from_exposed_end']
        else:
            names = self.solver.bind_measured_source(poses)
            half = np.broadcast_to(self.geometry.size / 2, (count, 3))
            group = (poses[:, :3, 3], poses[:, :3, :3], half)
            tray = self.geometry.trays[target['target_column'] // self.solver.task.columns]
            self.log(kind='rgbd_selected_geometry', turn=self._turn, source_centers_m=group[0].tolist(),
                     source_axes_world=group[1].tolist(), target_floor_m=tray.floor.tolist(),
                     target_axes_world=tray.axes.tolist(), association='physics handles bound after grounding')
        intent = {'object_ids': names,
                  'target_column': target['target_column'], 'first_row': target['first_row'],
                  'reason': plan.get('reason'), 'visual_source_ref': source['ref'], 'visual_target_ref': target['ref']}
        self.log(kind='batch_plan', turn=self._turn, intent=intent)
        return intent, answer, group, tray

    def _feedback(self, plan, **outcome):
        # Rejection details can contain true object names, coordinates or occupied rows.
        # Only broad outcomes and the Planner's own visual selections return to it.
        if 'accepted' in outcome:
            status = 'The visually planned batch was placed and verified.'
        else:
            reason = outcome['rejected']
            if reason.startswith('target_batch_capacity:'):
                status = 'The largest available target span fits at most ' + reason.split(':', 1)[1] + ' pieces.'
            elif reason.startswith('no_grasp_candidates:'):
                status = 'No collision-free grasp pose was found for this source group. The scene is unchanged.'
            elif reason.startswith('no_visible_source'):
                status = 'The source hint did not match a visible exposed end. Choose a clearer end on the current images.'
            elif reason.startswith('no_contiguous_target'):
                status = 'The destination hint did not match a free span of the requested length. Look again or change the batch size.'
            elif 'no_placement_candidates' in reason:
                status = 'The placement could not be reached without interference. Try a different free span or a different batch size.'
            elif 'grasp' in reason or 'contact_chain' in reason:
                status = 'The requested group could not be picked up and verified. Try another exposed end or size.'
            elif reason.startswith('invalid_'):
                status = 'The proposal or response format was invalid. Use the requested JSON fields and 0–1000 coordinates.'
            else:
                status = 'The batch could not be grounded or physically verified. Improve the pixel hints or choose a different batch.'
        fields = ('count', 'source_end_pixel_1000', 'target_center_pixel_1000')
        visual_selection = {key: plan[key] for key in fields if isinstance(plan, dict) and key in plan}
        return {'visual_selection': visual_selection, 'outcome': status}

    def _record_backtrack(self, recent):
        recent.append({'outcome': 'The system reverted the most recent accepted batch. Plan from the current images.'})

    def _counts_toward_backtrack(self, reason):
        prefixes = ('no_grasp_candidates:', 'no_visible_source')
        if self.placement_verifier is not None:
            prefixes += ('target_batch_capacity:', 'no_contiguous_target', 'invalid_')
        return not reason.startswith(prefixes)
