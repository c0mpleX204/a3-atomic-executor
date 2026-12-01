"""Online placement checks from fresh, calibrated target-box observations."""


class PlacementUnverified(RuntimeError):
    """The robot has released the batch, but its placement is still unknown."""


class PlacementVerifier:
    def __init__(self, capture, measure, *, columns, quotas, count_only):
        self.capture = capture
        self.measure = measure
        self.columns = columns
        self.quotas = tuple(quotas)
        self.count_only = count_only

    def initial_rows(self, expected_count):
        if expected_count == 0:
            return (frozenset(),) * (len(self.quotas) * self.columns)
        frames = []
        for camera in ('front', 'left_wrist', 'right_wrist'):
            frames.append(self.capture(camera))
            boxes = self.measure(frames)
            if (sum(len(box['centers_box_m']) for box in boxes) == expected_count
                    and all(not box['ambiguous_associations'] and not box['unassigned'] for box in boxes)):
                return tuple(frozenset(rows) for box in boxes for rows in box['occupied_rows'])
        raise PlacementUnverified('RGB-D evidence is incomplete for the initial occupied slots')

    def assess(self, row_claims, column, rows):
        expected = [set(old) for old in row_claims]
        expected[column].update(rows)
        counts = [sum(len(item) for item in expected[i:i + self.columns])
                  for i in range(0, len(expected), self.columns)]
        target = column // self.columns
        required = tuple(range(len(counts))) if tuple(counts) == self.quotas else (target,)
        frames = []
        for camera in ('front', 'left_wrist', 'right_wrist'):
            frames.append(self.capture(camera))
            boxes = self.measure(frames)
            for i, (box, count) in enumerate(zip(boxes, counts, strict=True)):
                first = i * self.columns
                expected_rows = [sorted(item) for item in expected[first:first + self.columns]]
                observed = len(box['centers_box_m'])
                if (box['ambiguous_associations'] or observed != count
                        or (count == 0 and box['observed_floor_fraction'] < .75)):
                    status = 'unknown'
                elif not self.count_only and (box['unassigned'] or box['occupied_rows'] != expected_rows):
                    status = 'fail'
                else:
                    status = 'pass'
                box.update(status=status, expected_count=count, observed_count=observed)
            if all(boxes[i]['status'] == 'pass' for i in required) and all(
                    len(box['centers_box_m']) <= count for box, count in zip(boxes, counts, strict=True)):
                return {'status': 'pass', 'target_box': target, 'required_boxes': list(required), 'boxes': boxes}
        status = 'fail' if any(boxes[i]['status'] == 'fail' for i in required) else 'unknown'
        return {'status': status, 'target_box': target, 'required_boxes': list(required), 'boxes': boxes}
