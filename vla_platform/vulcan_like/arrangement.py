"""Plan, constrain, solve, evaluate and backtrack one step at a time."""
from __future__ import annotations

from collections import Counter
from itertools import cycle
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import mujoco as mj
import numpy as np
from PIL import Image

from .bailian import APIError, image_part, json_content
from .constraints import Rejected


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def pixel(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all() or np.any((point < 0) | (point > 1000)):
        raise ValueError('hint must be [x,y] in normalized image coordinates 0..1000')
    return point


class SceneVisuals:
    def __init__(self, tools):
        self.tools = tools

    def frame(self):
        frame = self.tools.sensor.capture('front')
        self.tools.observation = frame
        return frame

    def highlight(self, frame, names, earlier=None):
        image = frame.rgb.copy()
        renderer = self.tools.renderer
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(self.tools.data, camera='front')
            segment = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()
        geoms = np.unique(segment[..., 0][segment[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)])
        for name, color in zip(names, cycle(((255, 220, 0), (50, 240, 130)))):
            body = self.tools.model.body(name).id
            ids = [g for g in geoms if g >= 0 and self.tools._ancestor(self.tools.model.geom_bodyid[g]) == body]
            mask = np.isin(segment[..., 0], ids) & (segment[..., 1] == int(mj.mjtObj.mjOBJ_GEOM))
            if not mask.any():
                continue
            image[mask] = (.55 * image[mask] + .45 * np.array(color)).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, color, 1)
            y, x = np.nonzero(mask)
            cv2.putText(image, name, (int(x.min()), max(12, int(y.min()) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1)
        if earlier and names:
            from .hover_evidence import project_pixel
            start = project_pixel(frame, earlier)
            end = project_pixel(frame, self.tools.data.xpos[self.tools.model.body(names[0]).id])
            if start is not None and end is not None:
                cv2.arrowedLine(image, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)),
                                (255, 210, 0), 2, tipLength=.13)
        return image

    def brief_catalog(self):
        query = self.tools.list_objects_in_area([0, 0, 1000, 1000])
        objects = []
        for entry in query['objects']:
            name = entry['object_name']
            body = self.tools.model.body(name).id
            if body in self.tools.env._cookie_bodies or body in (self.tools.env._source_bin_body, self.tools.env._target_bin_body):
                item = dict(entry)
                item['center_m'] = np.round(self.tools.data.xpos[body], 4).tolist()
                objects.append(item)
        return objects


class ModelRoles:
    def __init__(self, client, instruction):
        self.client = client
        self.instruction = instruction

    def _ask(self, role, system, context, *images):
        content = [{'type': 'text', 'text': json.dumps(context, ensure_ascii=False)}]
        content.extend(image_part(rgb) for rgb in images)
        return json_content(self.client.complete([{'role': 'system', 'content': system},
                                                  {'role': 'user', 'content': content}], role=role))

    def plan(self, current, state, catalog, history, failures, previous_image=None):
        from .agent import annotated_rgb
        images = [annotated_rgb(current)]
        if previous_image is not None:
            images.insert(0, previous_image)
        result = self._ask('constraint_planner',
            'Propose exactly one semantic step of the user task. JSON keys action, object, target, pixel_1000, reason. '
            'action is grasp (select one currently visible cookie; target=null), place (put the confirmed held '
            'cookie into the requested tray), or done (only after verification). '
            'Use only object IDs from the scene catalog or the held object. For grasp use an exposed cookie at '
            'a tray edge, prefer one near the robot pad instead of one in the middle of a dense row. '
            'Use normalized [x,y] from 0 to 1000 as a coarse screen hint. Do not generate a pose, angle, '
            'waypoints, speeds, gripper commands, or a full script. Avoid failed choices from the same step. '
            'The last image is current. An optional earlier image shows the most recent accepted edit.',
            {'task': self.instruction, 'robot_summary': state, 'visible_objects': catalog,
             'accepted_step_history': history[-6:], 'recent_failures': failures[-5:]}, *images)
        return result

    def constraints(self, intent, highlighted, object_geometry, target_geometry, probe):
        return self._ask('constraint_executor',
            'Translate just the current semantic step to a constraint JSON object. '
            'For grasp return relation="pinch_and_lift", contact="opposed_surfaces", approach="from_above", '
            'max_approach_tilt_deg (0 to 50). For place return relation="inside_and_supported", '
            'support="container_floor", orientation="preserve", release=true. '
            'Include reason. Geometry, IK and path planning use deterministic tools. '
            'No positions, angles other than a permitted tilt bound, waypoints, or motor commands.',
            {'intent': intent, 'selected_geometry': object_geometry, 'container_geometry': target_geometry,
             'ray_probe': probe}, highlighted)

    def assess(self, intent, before, after, proof, viewpoint):
        response = self._ask('constraint_evaluator_' + viewpoint,
            'Judge one physical step from two images plus deterministic observations. '
            'Return JSON with score (integer -2, -1, 0, 1 or 2) and reason. '
            'Positive means images and physical evidence support the requested step; negative requires a '
            'specific contradiction, wrong object, slip or misplaced item. Use 0 when ambiguous. '
            'A successful grasp has the highlighted object lifted in the gripper. A successful placement '
            'has the object released and resting inside the requested container. Compare before then after. '
            f'Prioritize {viewpoint}.',
            {'step': intent, 'physical_checks': proof}, before, after)
        score = response.get('score')
        if type(score) is not int or score not in range(-2, 3):
            raise APIError('Invalid step-evaluator score')
        return response


@dataclass
class Branch:
    state: tuple
    held: str | None
    placed: str | None
    frames: int
    image: object = None


class Arrangement:
    def __init__(self, roles, solver, movie_frames, output):
        self.roles = roles
        self.solver = solver
        self.visuals = SceneVisuals(solver.tools)
        self.movie = movie_frames
        self.output = Path(output)
        self.events = []

    def log(self, **entry):
        self.events.append(entry)
        write_json(self.output / 'events.json', self.events)

    def _save(self, branch):
        np.savez_compressed(self.output / f'checkpoint-{len(self.events):03d}.npz',
                            state=branch.state[0], action=branch.state[1], env_steps=branch.state[2],
                            success_hold_count=branch.state[3])

    def _restore(self, branch):
        self.solver.restore(branch.state)
        del self.movie[branch.frames:]

    def validate(self, intent, branch, catalog):
        action = intent.get('action')
        if action == 'done':
            if branch.placed is None:
                raise ValueError('Premature done. Physical release into the target is required.')
            return action, None, None, None
        target = intent.get('target')
        name = intent.get('object')
        if not isinstance(name, str):
            raise ValueError('A specific scene object id is required')
        self.solver.item(name)
        if action == 'grasp' and branch.held is None and branch.placed is None:
            if target is not None:
                raise ValueError('Grasp does not specify a destination')
            if name not in {entry['object_name'] for entry in catalog}:
                raise ValueError('Choose a visible object from the catalog')
            _, index = self.solver.item(name)
            if not self.solver.env.privileged_cookie_in_source(index):
                raise ValueError('Selected cookie is outside the source tray')
        elif action == 'place' and name == branch.held:
            if not isinstance(target, str) or target != self.solver.model.body(self.solver.env._target_bin_body).name:
                raise ValueError('Placement target must match the destination of this benchmark')
        else:
            raise ValueError('Step conflicts with verified holding/placement state')
        return action, name, target, pixel(intent.get('pixel_1000'))

    def _attempt(self, number, intent, branch, catalog):
        action, name, target, hint = self.validate(intent, branch, catalog)
        if action == 'done':
            return branch
        before = self.visuals.frame()
        names = [name] + ([target] if target else [])
        body, _ = self.solver.item(name)
        start_center = self.solver.data.xpos[body].tolist()
        highlighted = self.visuals.highlight(before, names)
        Image.fromarray(highlighted).save(self.output / f'step-{number:02d}-before.png')
        geometry = self.solver.tools.inspect_object(name)
        container = self.solver.tools.inspect_object(target) if target else None
        probe = self.solver.tools.ray_probe(hint)
        constraints = self.roles.constraints(intent, highlighted, geometry['obb_axes'],
                                            container['bounds_in_body_frame_m'] if container else None, probe)
        self.log(kind='constraints', intent=intent, constraints=constraints, ray=probe)
        if action == 'grasp':
            tilt = constraints.get('max_approach_tilt_deg')
            if (constraints.get('relation') != 'pinch_and_lift' or constraints.get('contact') != 'opposed_surfaces'
                    or constraints.get('approach') != 'from_above' or type(tilt) not in (int, float)
                    or not 0 <= tilt <= 50):
                raise ValueError('Invalid grasp constraints')
            candidates, rejected = self.solver.solve_grasp(name, tilt)
        else:
            if (constraints.get('relation') != 'inside_and_supported' or constraints.get('support') != 'container_floor'
                    or constraints.get('orientation') != 'preserve' or constraints.get('release') is not True):
                raise ValueError('Invalid placement constraints')
            # Intersect the image hint with the already-selected recipient's
            # floor height. Wall hits do not become direct motor targets.
            center, _, _ = self.solver.bounds(target)
            h, w = before.depth_m.shape
            ray = np.linalg.solve(before.K, [hint[0]*(w-1)/1000, hint[1]*(h-1)/1000, 1])
            ray = before.camera_to_output[:3, :3] @ ray
            origin = before.camera_to_output[:3, 3]
            hint_world = origin + ray * ((center[2]-origin[2])/ray[2]) if ray[2] < -.001 else None
            candidates, rejected = self.solver.solve_place(name, target, hint_world)
        self.log(kind='solve', action=action, candidates=[{'id': c.id, 'score': c.score, 'opening': c.opening,
                 'eef_poses': [pose.tolist() for pose, _ in c.waypoints]} for c in candidates],
                 screened_out=dict(Counter(rejected)))
        if not candidates:
            raise Rejected('no_feasible_candidate')
        outcomes = []
        for candidate in sorted(candidates, key=lambda c: c.score):
            self._restore(branch)
            print(f'{action} {name} candidate {candidate.id}', flush=True)
            try:
                if action == 'grasp':
                    proof = self.solver.execute_grasp(name, candidate)
                else:
                    proof = self.solver.execute_place(name, candidate)
                after = self.visuals.frame()
                marked_after = self.visuals.highlight(after, names, start_center)
                Image.fromarray(marked_after).save(self.output / f'step-{number:02d}-{candidate.id}-after.png')
                votes = [self.roles.assess(intent, highlighted, marked_after, proof, view)
                         for view in ('object identity', 'physical outcome')]
                self.log(kind='evaluate', candidate=candidate.id, proof=proof, votes=votes)
                score = sum(v['score'] for v in votes)
                if score > 0 and all(v['score'] >= 0 for v in votes):
                    saved = Branch(self.solver.checkpoint(), name if action == 'grasp' else None,
                                   name if action == 'place' else None, len(self.movie), marked_after)
                    outcomes.append((score, saved, self.movie[branch.frames:]))
                    if all(v['score'] > 0 for v in votes):
                        break
                else:
                    self.log(kind='candidate_rejected', candidate=candidate.id, reason='visual_votes')
            except Rejected as exc:
                self.log(kind='candidate_rejected', candidate=candidate.id, reason=str(exc))
        if not outcomes:
            self._restore(branch)
            raise Rejected('all_execution_candidates_rejected')
        _, accepted, frames = max(outcomes, key=lambda item: item[0])
        self._restore(branch)
        self.solver.restore(accepted.state)
        self.movie.extend(frames)
        return accepted

    def run(self, max_plans=7):
        branches = [Branch(self.solver.checkpoint(), None, None, len(self.movie))]
        history, failures = [], []
        misses, anchor, deepest = 0, 0, 0
        for turn in range(1, max_plans + 1):
            branch = branches[-1]
            current = self.visuals.frame()
            catalog = self.visuals.brief_catalog()
            robot = self.solver.tools.robot_state()
            intent = self.roles.plan(current, {'held': branch.held, 'placed': branch.placed,
                'pad_center_m': robot['pad_center_world_m']}, catalog, history, failures, branch.image)
            print(f'Planner {turn}: {intent.get("action")} {intent.get("object")}', flush=True)
            self.log(kind='plan', turn=turn, intent=intent)
            try:
                accepted = self._attempt(turn, intent, branch, catalog)
            except APIError:
                self._restore(branch)
                raise
            except (Rejected, ValueError) as exc:
                self._restore(branch)
                failures.append({'depth': len(branches)-1, 'intent': intent, 'reason': str(exc)})
                self.log(kind='step_rejected', **failures[-1])
                misses += 1
                if misses >= 2 and len(branches) > 1:
                    anchor = min(anchor // 2, len(branches)-2)
                    del branches[anchor+1:]
                    del history[anchor:]
                    self._restore(branches[-1])
                    self.log(kind='backtrack', to_depth=anchor)
                    misses = 0
                continue
            if accepted is branch:
                return branch.placed
            branches.append(accepted)
            history.append(intent)
            self._save(accepted)
            self.log(kind='step_accepted', action=intent['action'], held=accepted.held, placed=accepted.placed)
            misses = 0
            if len(history) > deepest:
                deepest = anchor = len(history)
            if accepted.placed:
                return accepted.placed
        return None
