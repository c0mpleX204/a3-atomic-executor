"""Feedback-driven A3 packing search. The model selects object IDs and target rows."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .arrangement import Arrangement, ModelRoles, write_json
from .constraints import Rejected
from .placement_verification import PlacementUnverified


def free_runs(rows):
    runs = []
    for row in sorted(rows):
        if not runs or runs[-1][-1] != row - 1:
            runs.append([])
        runs[-1].append(row)
    return runs


class PackingRoles(ModelRoles):
    def choose(self, frame, state, recent):
        return self._ask('packing_planner',
            'Plan the next batch in the A3 original 20-cookie task: left target box must be 10 per column. '
            'You decide which source cookie IDs, how many in this pinch, which target column and starting row. '
            'Return flat JSON: object_ids (distinct ID strings ordered in one contiguous source-column '
            'segment exposed at either end), target_column (0 or 1), first_row (0 to 9), '
            'reason, later_fit (why remaining rows and gripper access will stay usable). '
            'There is no fixed batch count, source row scheme or placement sequence. Use the inventory. '
            'A single pinch can hold a contiguous group. Consider using the full vacant run when its corresponding '
            'source group is suitable, since multiple insertions side by side leave less room for pads. '
            'Prefer leaving an uninterrupted span and lateral release clearance; use solver feedback '
            'to change your chosen group, size or destination. Do not repeat rejected combinations. '
            'Free row labels are discrete packing-cell coordinates, not motor commands.',
            {'task': self.instruction, 'state': state, 'last_attempts': recent[-5:]}, frame.rgb)

    def packing_constraints(self, action, intent, highlighted, proof=None):
        if action == 'grasp':
            rules = ('Return flat JSON with relation="pinch_and_lift", max_approach_tilt_deg (0 to 50), reason. '
                     'Preserve all selected IDs. Opposing jaws must compress the selected contiguous group; '
                     'a permissive tilt bound lets the solver try vertical and oblique approaches.')
        else:
            rules = ('Return flat JSON with relation="inside_and_supported", orientation="upright_aligned", '
                     'release=true, reason. Preserve the selected column and contiguous rows and keep space '
                     'for remaining pieces. The solver chooses numeric poses, paths and release gap.')
        return self._ask('packing_executor_' + action, rules,
                         {'selected_step': intent, 'grasp_evidence': proof}, highlighted)


@dataclass
class PackingBranch:
    snapshot: tuple
    frames: int
    packed: tuple
    occupied_rows: tuple


class Packing(Arrangement):
    def __init__(self, roles, solver, movie_frames, output, *, initial_rows=None, placement_verifier=None):
        super().__init__(roles, solver, movie_frames, output)
        self.selected_label = ''
        self.row_claims = solver.occupied() if initial_rows is None else initial_rows
        self.initial_occupied_count = sum(map(len, self.row_claims))
        self.plan_limit_reached = False
        self.placement_verifier = placement_verifier

    def capture_branch(self):
        return PackingBranch(self.solver.checkpoint(), len(self.movie), self.solver.packed(), self.row_claims)

    def rewind(self, branch):
        self.solver.restore(branch.snapshot)
        self.row_claims = branch.occupied_rows
        del self.movie[branch.frames:]

    def _inventory(self):
        env = self.solver.env
        columns = {}
        for index, body in enumerate(env._cookie_bodies):
            if env.privileged_cookie_in_source(index):
                x, y, _ = self.solver.data.xpos[body]
                nominal = (env.SOURCE_POSITIONS[index][0] if self.solver.task.scenario else
                           min((offset[0] for offset in env.SOURCE_POSITIONS), key=lambda p: abs(p-x)))
                columns.setdefault(nominal, []).append((y, self.solver.model.body(body).name))
        source = []
        for _, objects in sorted(columns.items()):
            previous_y = None
            for y, name in sorted(objects):
                if previous_y is None or (self.solver.task.scenario and y - previous_y > .011):
                    source.append([])
                source[-1].append(name)
                previous_y = y
        physical_occupancy = self.solver.occupied()
        counts = self.solver.task.counts(self.solver.task.packed_by_box())
        return {'source_columns_low_world_x_first': source,
                **self._destination_inventory(counts, physical_occupancy)}

    def _destination_inventory(self, counts, physical_occupancy):
        task = self.solver.task
        columns = []
        for i, rows in enumerate(self.row_claims):
            box = i // task.columns
            begin = box * task.columns
            room = task.quotas[box] - sum(counts[begin:begin + task.columns])
            columns.append({'column': i, 'filled': counts[i], 'box_room': room,
                            'reserved_rows': sorted(rows),
                            'nearest_cells_from_measured_positions': sorted(physical_occupancy[i]),
                            'free_runs': free_runs(set(range(task.rows)) - rows)})
        return {'target_columns': columns, 'held': None,
                'remaining': task.goal + self.initial_occupied_count - sum(counts)}

    def _validate(self, intent, inventory):
        names = intent.get('object_ids')
        column = intent.get('target_column')
        row = intent.get('first_row')
        if not isinstance(names, list) or not 1 <= len(names) <= 10 or any(not isinstance(x,str) for x in names) or len(set(names)) != len(names):
            raise Rejected('select_1_to_10_distinct_cookie_ids')
        n = len(names)
        strips = inventory.get('source_columns_low_world_x_first')
        if strips is not None and not any(set(names) in (set(c[:n]), set(c[-n:])) for c in strips if len(c) >= n):
            raise Rejected('select_an_exposed_contiguous_source_group')
        if type(column) is not int or not 0 <= column < len(self.row_claims) or type(row) is not int:
            raise Rejected('invalid_target_column_or_first_row')
        destination = inventory['target_columns'][column]
        rows = set(range(row,row+n))
        available = set().union(*destination['free_runs'])
        if not rows <= available or n > destination['box_room'] or n + destination['filled'] > self.solver.task.rows:
            raise Rejected('batch_exceeds_available_target_space')
        future = free_runs(available-rows)
        self.log(kind='lookahead', proposed_rows=sorted(rows), free_runs_after=future,
                 largest_remaining_run=max(map(len,future), default=0))
        return names,column,row

    def _attempt_batch(self, turn, intent, inventory, branch, grasp_constraints, measured, tray):
        names,column,row = self._validate(intent,inventory)
        frame = self.visuals.frame()
        highlight = self.visuals.highlight(frame, names)
        Image.fromarray(highlight).save(self.output / f'batch-{turn:02d}-selected.png')
        constraints = (self.roles.packing_constraints('grasp',intent,highlight)
                       if grasp_constraints is None else grasp_constraints)
        tilt = constraints.get('max_approach_tilt_deg')
        if constraints.get('relation') != 'pinch_and_lift' or type(tilt) not in (float,int) or not 0 <= tilt <= 50:
            raise Rejected('invalid_model_grasp_constraints')
        grasp, screened = self.solver.grasp_candidates(names, tilt, measured=measured)
        self.log(kind='grasp_solve', model_constraints=constraints, candidates=[x.id for x in grasp], rejected=dict(Counter(screened)))
        if not grasp:
            raise Rejected(f'no_grasp_candidates:{dict(Counter(screened))}')
        verifier = self.placement_verifier
        failures = []
        for candidate in sorted(grasp,key=lambda c:c.score):
            self.rewind(branch)
            try:
                grip, attachment = self.solver.grasp_group(names, candidate, measured)
                self.log(kind='grasp_physics', candidate=candidate.id, proof=grip)
                if verifier is None:
                    after_grip = self.visuals.highlight(self.visuals.frame(), names)
                    vote = self.roles.assess({'action':'grasp','objects':names},highlight,after_grip,grip,'group lift')
                    self.log(kind='grasp_evaluate', candidate=candidate.id, vote=vote)
                    if vote['score'] < 0:
                        raise Rejected('visual_grasp_contradiction')
                    constraints = self.roles.packing_constraints('place',intent,after_grip,grip)
                    if (constraints.get('relation') != 'inside_and_supported'
                            or constraints.get('orientation') != 'upright_aligned'
                            or constraints.get('release') is not True):
                        raise Rejected('invalid_model_placement_constraints')
                else:
                    constraints = {'relation': 'inside_and_supported', 'orientation': 'upright_aligned',
                                   'release': True}
                before_place = self.capture_branch()
                placements, screened = self.solver.place_candidates(
                    names, column, row, occupied_rows=self.row_claims[column],
                    measured_tray=tray, measured_attachment=attachment)
                self.log(kind='place_solve',model_constraints=constraints,candidates=[x.id for x in placements],
                         rejected=dict(Counter(screened)))
                if not placements:
                    raise Rejected(f'no_placement_candidates:{dict(Counter(screened))}')
                for candidate_place in sorted(placements,key=lambda c:c.score):
                    self.rewind(before_place)
                    try:
                        proof = self.solver.place_group(names,candidate_place)
                        if verifier is not None:
                            verification = verifier.assess(self.row_claims, column, candidate_place.rows)
                            self.log(kind='placement_verify_rgbd', turn=turn, candidate=candidate_place.id,
                                     verification=verification, proof=proof)
                            if verification['status'] == 'unknown':
                                raise PlacementUnverified('RGB-D evidence is incomplete after placement')
                            if verification['status'] == 'fail':
                                raise Rejected('placement_rgbd_mismatch')
                        result = self.visuals.highlight(self.visuals.frame(), names)
                        if verifier is None:
                            vote = self.roles.assess({'action':'place','objects':names,'column':column,'first_row':row},
                                                     after_grip,result,proof,'group placement')
                            self.log(kind='placement_evaluate',candidate=candidate_place.id,vote=vote,proof=proof)
                            if vote['score'] < 0:
                                raise Rejected('visual_placement_contradiction')
                        Image.fromarray(result).save(self.output / f'batch-{turn:02d}-placed.png')
                        self.row_claims = tuple(old | frozenset(candidate_place.rows) if i == column else old
                                                for i,old in enumerate(self.row_claims))
                        return proof
                    except Rejected as exc:
                        failures.append(str(exc))
                        self.log(kind='placement_rejected', candidate=candidate_place.id, reason=str(exc))
            except Rejected as exc:
                failures.append(str(exc))
                self.log(kind='grasp_branch_rejected', candidate=candidate.id, reason=str(exc))
        raise Rejected(f'candidate_search_exhausted:{dict(Counter(failures))}')

    def _plan(self, turn, frame, inventory, recent):
        intent = self.roles.choose(frame, inventory, recent)
        self.log(kind='batch_plan', turn=turn, inventory=inventory, intent=intent)
        return intent

    def _ground(self, frame, plan, inventory):
        return plan, None, None, None

    def _feedback(self, plan, **outcome):
        return {'intent': plan, **outcome}

    def _record_backtrack(self, recent):
        pass

    def _counts_toward_backtrack(self, reason):
        return True

    def run(self, max_plans=18, recent=None, *, allow_repack_backtrack=True):
        branches = [self.capture_branch()]
        recent = list(recent or [])
        misses = 0
        for turn in range(1,max_plans+1):
            before = branches[-1]
            inventory = self._inventory()
            if inventory['remaining'] <= 0:
                return before.packed
            frame = self.visuals.frame()
            plan = None
            try:
                plan = self._plan(turn,frame,inventory,recent)
                intent, grasp_constraints, measured, tray = self._ground(frame,plan,inventory)
                ids = intent.get('object_ids', [])
                count = len(ids) if isinstance(ids, list) else 0
                self.selected_label = f'batch {turn} | {count} cookies | col {intent.get("target_column")} row {intent.get("first_row")}'
                print(f'{self.selected_label} | {ids}',flush=True)
                proof = self._attempt_batch(turn, intent, inventory, before, grasp_constraints, measured, tray)
            except Rejected as exc:
                self.rewind(before)
                reason = str(exc)
                recent.append(self._feedback(plan, rejected=reason))
                self.log(kind='batch_rejected', turn=turn, reason=reason)
                print(f'  rejected: {exc}',flush=True)
                if not allow_repack_backtrack or not self._counts_toward_backtrack(reason):
                    continue
                misses += 1
                if misses >= 3 and len(branches)>1:
                    removed = branches.pop()
                    self.rewind(branches[-1])
                    self.log(kind='repack_backtrack',removed=list(removed.packed),restored=list(branches[-1].packed))
                    self._record_backtrack(recent)
                    misses = 0
                continue
            misses = 0
            recent.append(self._feedback(plan,accepted=proof))
            branch = self.capture_branch()
            branches.append(branch)
            self.log(kind='batch_accepted',turn=turn,proof=proof)
            state, action, env_steps, hold = branch.snapshot[:4]
            claims = {f'rows_{i}': sorted(rows) for i, rows in enumerate(self.row_claims)}
            if self.solver.task.scenario:
                claims['scenario_hold_count'] = branch.snapshot[4]
            np.savez_compressed(self.output / f'packing-{turn:02d}.npz', state=state, action=action,
                                env_steps=env_steps, success_hold_count=hold, **claims)
            print(f'  accepted: {proof["target_count"] - self.initial_occupied_count}/{self.solver.task.goal}, '
                  f'columns {proof["target_columns"]}', flush=True)
        self.plan_limit_reached = self._inventory()['remaining'] > 0
        return branches[-1].packed
