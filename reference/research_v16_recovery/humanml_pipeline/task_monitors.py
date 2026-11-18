"""Shared causal task monitors used by runtime, provider qualification and benchmarks.
Completion always requires current, consecutive physical dwell. No model imports.
"""

import numpy as np

FULLBODY_TASKS = {
    'left_raise_lower': dict(
        category='upper_single',
        actor_text='a person raises their left arm above shoulder height, then lowers that arm to their side and stands still.',
        expected_events=['left_raised', 'left_lowered'],
    ),
    'right_raise_lower': dict(
        category='upper_single',
        actor_text='a person raises their right arm above shoulder height, then lowers that arm to their side and stands still.',
        expected_events=['right_raised', 'right_lowered'],
    ),
    'left_then_right': dict(
        category='upper_sequential',
        actor_text='a person raises their left arm above shoulder height and lowers it, then raises their right arm above shoulder height and lowers it, and stands still.',
        expected_events=['left_raised', 'left_lowered', 'right_raised', 'right_lowered'],
    ),
    'right_then_left': dict(
        category='upper_sequential',
        actor_text='a person raises their right arm above shoulder height and lowers it, then raises their left arm above shoulder height and lowers it, and stands still.',
        expected_events=['right_raised', 'right_lowered', 'left_raised', 'left_lowered'],
    ),
    'squat_then_stand': dict(
        category='fullbody_vertical',
        actor_text='a person squats down low, then stands back up straight and stands still.',
        expected_events=['squatted_down', 'stood_up'],
    ),
    'jump_once': dict(
        category='fullbody_vertical',
        actor_text='a person jumps up high in place, lands on both feet, and stands still.',
        expected_events=['jumped_airborne', 'landed_feet'],
    ),
    'turn_left': dict(
        category='fullbody_locomotion',
        actor_text='a person turns to their left, stops, and stands still.',
        expected_events=['turned_left', 'turn_stabilized'],
    ),
    'turn_right': dict(
        category='fullbody_locomotion',
        actor_text='a person turns to their right, stops, and stands still.',
        expected_events=['turned_right', 'turn_stabilized'],
    ),
}

class FullBodyTaskMonitor:
    """Causal ordered event and physical settling monitor across all 8 upper-body, sequential, and full-body tasks."""

    def __init__(self, task_name):
        if task_name not in FULLBODY_TASKS:
            raise ValueError(f'unknown task_name: {task_name}')
        self.task_name = task_name
        self.expected = FULLBODY_TASKS[task_name]['expected_events']
        self.frames = []
        self.events = []
        self.stable = 0
        self.settled_frame = None
        # Internal state for each family
        self.arm_state = {'left': 'down', 'right': 'down'}
        self.arm_cnt = {'left': 0, 'right': 0}
        self.phase_idx = 0
        self.phase_cnt = 0
        self.ref_root_y = None
        self.ref_heading = None

    @staticmethod
    def _heading(j):
        side = j[2] - j[1]
        return float(np.arctan2(side[2], side[0]))

    def observe(self, frame_or_joints):
        j = np.asarray(frame_or_joints.joints if hasattr(frame_or_joints, 'joints') else frame_or_joints, dtype=np.float64)
        self.frames.append(j)
        t = len(self.frames) - 1
        if self.ref_root_y is None and t >= 0:
            self.ref_root_y = float(j[0, 1])
            self.ref_heading = self._heading(j)

        if self.task_name in {'left_raise_lower', 'right_raise_lower', 'left_then_right', 'right_then_left'}:
            L = float(j[20, 1] - j[16, 1])
            R = float(j[21, 1] - j[17, 1])
            for side, sig in [('left', L), ('right', R)]:
                if self.arm_state[side] == 'down':
                    self.arm_cnt[side] = self.arm_cnt[side] + 1 if sig > 0.15 else 0
                    if self.arm_cnt[side] >= 3:
                        self.arm_state[side] = 'up'
                        self.arm_cnt[side] = 0
                        self.events.append(dict(event=f'{side}_raised', frame=t))
                else:
                    self.arm_cnt[side] = self.arm_cnt[side] + 1 if sig < -0.25 else 0
                    if self.arm_cnt[side] >= 3:
                        self.arm_state[side] = 'down'
                        self.arm_cnt[side] = 0
                        self.events.append(dict(event=f'{side}_lowered', frame=t))

        elif self.task_name == 'squat_then_stand':
            # Root height above lowest foot (pelvis-to-support-foot clearance)
            pelvis_clearance = float(j[0, 1] - j[[7, 10, 8, 11], 1].min())
            if t == 0:
                self.ref_clearance = max(pelvis_clearance, 0.85)
            dy = pelvis_clearance - self.ref_clearance
            if self.phase_idx == 0:
                self.phase_cnt = self.phase_cnt + 1 if dy < -0.18 else 0
                if self.phase_cnt >= 3:
                    self.phase_idx = 1
                    self.phase_cnt = 0
                    self.events.append(dict(event='squatted_down', frame=t))
            elif self.phase_idx == 1:
                self.phase_cnt = self.phase_cnt + 1 if dy > -0.06 else 0
                if self.phase_cnt >= 3:
                    self.phase_idx = 2
                    self.phase_cnt = 0
                    self.events.append(dict(event='stood_up', frame=t))
            elif self.phase_idx == 2:
                self.phase_cnt = self.phase_cnt + 1 if dy < -0.18 else 0
                if self.phase_cnt >= 3:
                    self.phase_idx = 1
                    self.phase_cnt = 0
                    self.events.append(dict(event='squatted_down', frame=t))

        elif self.task_name == 'jump_once':
            fy = float(j[[7, 10, 8, 11], 1].min())
            if self.phase_idx == 0:
                self.phase_cnt = self.phase_cnt + 1 if fy > 0.12 else 0
                if self.phase_cnt >= 2:
                    self.phase_idx = 1
                    self.phase_cnt = 0
                    self.events.append(dict(event='jumped_airborne', frame=t))
            elif self.phase_idx == 1:
                self.phase_cnt = self.phase_cnt + 1 if fy < 0.04 else 0
                if self.phase_cnt >= 3:
                    self.phase_idx = 2
                    self.phase_cnt = 0
                    self.events.append(dict(event='landed_feet', frame=t))
            elif self.phase_idx == 2:
                self.phase_cnt = self.phase_cnt + 1 if fy > 0.12 else 0
                if self.phase_cnt >= 2:
                    self.phase_idx = 1
                    self.phase_cnt = 0
                    self.events.append(dict(event='jumped_airborne', frame=t))

        elif self.task_name in {'turn_left', 'turn_right'}:
            # Unwrapped yaw difference relative to initial heading
            cur_h = self._heading(j)
            dh = float(np.arctan2(np.sin(cur_h - self.ref_heading), np.cos(cur_h - self.ref_heading)))
            # Signed cumulative hip-heading change in the HumanML convention.
            if t == 0:
                self.cum_yaw = 0.0
                self.prev_h = cur_h
            else:
                step_dh = float(np.arctan2(np.sin(cur_h - self.prev_h), np.cos(cur_h - self.prev_h)))
                self.cum_yaw += step_dh
                self.prev_h = cur_h
            # In MoMask / HumanML3D hip vector side = j[2] - j[1]:
            # turn_left produces cum_yaw < -0.30 rad; turn_right produces cum_yaw > +0.30 rad
            target_turn = (self.cum_yaw < -0.30) if self.task_name == 'turn_left' else (self.cum_yaw > 0.30)
            wrong_turn = (self.cum_yaw > 0.30) if self.task_name == 'turn_left' else (self.cum_yaw < -0.30)
            ev_name = 'turned_left' if self.task_name == 'turn_left' else 'turned_right'
            wrong_name = 'turned_right' if self.task_name == 'turn_left' else 'turned_left'
            if wrong_turn and not any(e['event'] == wrong_name for e in self.events):
                self.events.append(dict(event=wrong_name, frame=t))
            if self.phase_idx == 0:
                self.phase_cnt = self.phase_cnt + 1 if target_turn else 0
                if self.phase_cnt >= 3:
                    self.phase_idx = 1
                    self.phase_cnt = 0
                    self.events.append(dict(event=ev_name, frame=t))
            elif self.phase_idx == 1 and t >= 1:
                step_dh = abs(float(np.arctan2(np.sin(cur_h - self._heading(self.frames[-2])), np.cos(cur_h - self._heading(self.frames[-2])))))
                self.phase_cnt = self.phase_cnt + 1 if (target_turn and step_dh < 0.025) else 0
                if self.phase_cnt >= 2:
                    self.phase_idx = 2
                    self.phase_cnt = 0
                    self.events.append(dict(event='turn_stabilized', frame=t))

        observed_names = [e['event'] for e in self.events]
        events_matched = (observed_names == self.expected)
        if self.task_name in {'left_raise_lower', 'right_raise_lower', 'left_then_right', 'right_then_left'}:
            events_matched = events_matched and self.arm_state['left'] == 'down' and self.arm_state['right'] == 'down'

        if events_matched and t >= 1:
            prev = self.frames[-2]
            v = np.linalg.norm((j - prev) * 20.0, axis=-1)
            ok = bool(v[0] <= 0.08 and v.mean() <= 0.20 and v[[7, 10, 8, 11]].max() <= 0.20 and j[[7, 10, 8, 11], 1].min() >= -0.01)
            self.stable = self.stable + 1 if ok else 0
            if self.stable >= 6:
                self.settled_frame = t - self.stable + 1
            else:
                self.settled_frame = None
        else:
            self.stable = 0
            self.settled_frame = None

    @property
    def events_exact_once(self):
        ok = [e['event'] for e in self.events] == self.expected
        if self.task_name in {'left_raise_lower', 'right_raise_lower', 'left_then_right', 'right_then_left'}:
            ok = ok and self.arm_state['left'] == 'down' and self.arm_state['right'] == 'down'
        return ok

    @property
    def is_complete(self):
        return self.events_exact_once and self.stable >= 6

    def snapshot(self):
        return dict(
            task=self.task_name,
            expected_events=self.expected,
            observed_events=self.events,
            events_exact_once=self.events_exact_once,
            settled_frame=self.settled_frame,
            stable_frames=self.stable,
            complete_proxy=self.is_complete,
            completion_requires_current_dwell=True,
            semantic_ground_truth=False,
        )


TASKS = {k: v for k, v in FULLBODY_TASKS.items() if k in {"left_raise_lower", "right_raise_lower", "left_then_right", "right_then_left"}}


class OrderedTaskMonitor(FullBodyTaskMonitor):
    def __init__(self, task_name):
        if task_name not in TASKS:
            raise ValueError(task_name)
        super().__init__(task_name)


class PhysicalDwellMonitor:
    def __init__(self, required_frames=6):
        self.required_frames = required_frames
        self.previous = None
        self.stable = 0

    def observe(self, frame):
        j = np.asarray(frame.joints if hasattr(frame, "joints") else frame, dtype=np.float64)
        if self.previous is not None:
            v = np.linalg.norm((j - self.previous) * 20.0, axis=-1)
            ok = bool(v[0] <= .08 and v.mean() <= .20 and v[[7, 10, 8, 11]].max() <= .20 and j[[7, 10, 8, 11], 1].min() >= -.01)
            self.stable = self.stable + 1 if ok else 0
        self.previous = j

    @property
    def is_complete(self):
        return self.stable >= self.required_frames

    def snapshot(self):
        return dict(stable_frames=self.stable, complete_proxy=self.is_complete)
