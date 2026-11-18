"""Content-authoritative asynchronous execution with reserved future playback anchors.
Shared application and benchmark protocol:
- FD provides immediate streaming response, bounded kinematic bridge, and natural settling.
- Replaceable T2M provides authoritative target action content and global order.
- Physical seam gate checks every bridge before committing to ContentHandoff.
- Event-verified prefix progression: never skips target prefix using pose similarity alone;
  only skips a prefix when causal event evidence confirms those events already occurred in played history.
- Target exhaustion enters AWAIT_SETTLE; COMPLETE is reached only after ordered events + physical settling.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .contracts import Clip, Frame, digest
from .content_handoff import ContentHandoff
from .metrics import continuity
from .motion_integrity import PARENTS, verify_target_content, verify_native_joints
from .task_monitors import TASKS, OrderedTaskMonitor, FullBodyTaskMonitor, PhysicalDwellMonitor
from .execution_progress import ExecutionMonitor, align_prefix

SETTLE_TEXT = 'a person stands still with arms relaxed at their sides.'


def make_task_monitor(task_kind):
    if task_kind is None:
        return None
    if task_kind in TASKS:
        return OrderedTaskMonitor(task_kind)
    if task_kind in {'squat_then_stand', 'jump_once', 'turn_left', 'turn_right'}:
        return FullBodyTaskMonitor(task_kind)
    if task_kind in {'raise_lower', 'stop'}:
        return ExecutionMonitor(task_kind)
    raise ValueError(f'unsupported task_kind: {task_kind}')


def monitor_events_list(mon):
    if mon is None:
        return []
    snap = mon.snapshot()
    return snap.get('observed_events', snap.get('events', []))


def monitor_is_complete(mon):
    if mon is None:
        return False
    if hasattr(mon, 'is_complete'):
        return bool(mon.is_complete)
    return mon.phase == 'complete_proxy'


def monitor_events_satisfied(mon):
    if mon is None:
        return False
    if hasattr(mon, 'events_exact_once'):
        return bool(mon.events_exact_once)
    if mon.kind == 'stop':
        return True
    return {'raised_proxy', 'lowered_proxy'} <= {e['event'] for e in mon.events}


def verify_bridge_seam(history13, bridge, tail, *, source_goal=None, target_start=0, physical_only=False):
    """Check physical boundaries and verify tail against the independently retained source."""
    h13, bridge, tail = tuple(history13[-13:]), tuple(bridge), tuple(tail)
    if len(h13) < 2 or len(bridge) < 2 or len(tail) < 2:
        return dict(passed=False, checks=dict(valid_lengths=False), seams=[])
    full = h13 + bridge + tail
    seams = [continuity(full, len(h13)), continuity(full, len(h13) + len(bridge))]
    j = np.asarray([f.joints for f in full], dtype=np.float64)
    foot = j[len(h13):len(h13) + len(bridge), [7, 10, 8, 11]]
    speed = np.linalg.norm(np.diff(foot, axis=0)[..., [0, 2]], axis=-1) * 20.
    low = (foot[:-1, :, 1] < .05) & (foot[1:, :, 1] < .05)
    slide = float(speed[low].mean()) if low.any() else None
    bones = np.linalg.norm(j[:, 1:] - j[:, np.asarray(PARENTS[1:])], axis=-1)
    bone_rms = float(np.sqrt(((bones[len(h13):len(h13) + len(bridge)] - bones[:len(h13)].mean(0)) ** 2).mean()))
    checks = dict(finite=bool(np.isfinite(j).all()),
                  foot_above_minus1cm=float(foot[..., 1].min()) >= -.01,
                  root_boundary_step_le10cm=all(s['root_step_m'] <= .10 for s in seams),
                  boundary_acc_le25=all(s['boundary_acceleration'] <= 25. for s in seams),
                  gap_bone_RMS_le2cm=bone_rms <= .02,
                  lowfoot_slide_le_point3=slide is None or slide <= .30)
    placement = None
    if not physical_only:
        checks['source_native20fps'] = bool(source_goal is not None and source_goal.fps == 20
                                           and 0 <= target_start < len(source_goal.frames))
        if checks['source_native20fps']:
            content = verify_target_content(source_goal.frames[target_start:], tail)
            checks.update(content['checks'])
            placement = content['placement']
        checks['native_joints_consistent'] = verify_native_joints(full)
    return dict(passed=all(checks.values()), checks=checks, seams=seams,
                content_verified=not physical_only and source_goal is not None,
                placement=placement, gap_minfoot=float(foot[..., 1].min()),
                gap_slide=slide, gap_bone_RMS=bone_rms)


def verified_event_progress_start(played_command_frames, goal_clip, task_kind, *, diagnostic_dtw=False):
    """Skip only an ordered event prefix that is evidenced by the actual reserved history.

    A partial action is admissible (e.g. an observed raise without a lower) only when
    it matches both the requested event prefix and the original target's prefix.
    The worker additionally checks the complete proposed continuation for duplicates.
    The reserved prefix must all have played before commit; candidate bridge events
    never count as evidence of consumed target content.
    """
    dtw_info = (align_prefix(played_command_frames, goal_clip) if diagnostic_dtw else
                dict(reason='DTW_not_used_for_content_consumption'))
    base = dict(start_frame=0, verified_consumed_prefix=False, dtw_candidate=dtw_info)
    if task_kind is None or task_kind == 'stop' or len(played_command_frames) < 3:
        return dict(base, reason='no_verified_event_prefix')
    mon_played, mon_goal = make_task_monitor(task_kind), make_task_monitor(task_kind)
    for frame in played_command_frames:
        mon_played.observe(frame)
    for frame in goal_clip.frames:
        mon_goal.observe(frame)
    played_events = [e['event'] for e in monitor_events_list(mon_played)]
    goal_events = monitor_events_list(mon_goal)
    expected = getattr(mon_played, 'expected', None)
    n = len(played_events)
    if (not n or expected is None or played_events != expected[:n]
            or [e['event'] for e in goal_events[:n]] != played_events):
        return dict(base, reason='unverified_or_incorrect_event_prefix')
    start = int(goal_events[n - 1]['frame']) + 1
    if not 0 < start <= len(goal_clip.frames) - 13:
        return dict(base, reason='no_sufficient_target_suffix')
    return dict(start_frame=start, verified_consumed_prefix=True, consumed_events=played_events,
                dtw_candidate=dtw_info, reason='verified_ordered_event_prefix_skip')


class _CompatControlView:
    """Exposes a Controller-compatible snapshot/trace/committed view backed by ContentHandoff."""

    def __init__(self, loop):
        self._loop = loop

    @property
    def revision(self):
        return self._loop.handoff.revision

    @property
    def state(self):
        ph = self._loop.handoff.phase
        if self._loop.error_state:
            return 'ERROR'
        if ph in {'IDLE', 'HOLD'}:
            return 'HOLD'
        if ph == 'COMPLETE':
            return 'STOPPED' if self._loop.stop_after else 'HOLD'
        if self._loop.stop_after:
            return 'STOPPING'
        return ph

    @property
    def committed(self):
        return self._loop.handoff.played

    @property
    def pending(self):
        return self._loop.pending_buffer

    @property
    def trace(self):
        return self._loop.trace

    @property
    def completions(self):
        return self._loop.completions

    @property
    def underruns(self):
        return self._loop.underruns

    def play(self, n=1):
        return self._loop.play(n)

    def snapshot(self):
        return dict(
            revision=self.revision,
            state=self.state,
            phase=self._loop.handoff.phase,
            committed=len(self.committed),
            pending=len(self.pending) + len(self._loop.handoff.queue),
            underruns=self.underruns,
            completions=self.completions,
            response_waiting_for_target=self._loop.response_waiting_for_target,
        )


class ContentHandoffLoop:
    """One execution path for applications and benchmarks, with reserved future anchors."""

    def __init__(self, fd, provider, mode='async_content_handoff', initial_history=(),
                 max_packets=96, max_bridge_retries=3, bridge_reserve_frames=12,
                 response_prefetch_frames=24, settle_prefetch_frames=20, clock=None, response_guard='off',
                 handoff_policy='reserved', handoff_margin_frames=3, proactive_recovery=False, recovery_lowwater_frames=2, bridge_gap_candidates=(16,)):
        import time
        if mode == 'async_progress':
            mode = 'async_content_handoff'
        if mode not in {'FD_only', 'soft_future_v1', 'wait_T2M', 'async_content_handoff'}:
            raise ValueError(f'unsupported mode: {mode}')
        if response_guard not in {'off', 'reject', 'brake', 'viable'}:
            raise ValueError('invalid response guard')
        if response_guard in {'brake', 'viable'} and getattr(fd, 'bridge_backend', 'analytic') != 'analytic':
            raise ValueError('guard brake requires CPU analytic backend')
        if handoff_policy not in {'reserved', 'eager'} or handoff_margin_frames < 1:
            raise ValueError('invalid handoff policy/margin')
        if handoff_policy == 'eager' and getattr(fd, 'bridge_backend', 'analytic') != 'analytic':
            raise ValueError('concurrent eager bridge requires analytic backend')
        self.handoff_policy, self.handoff_margin_frames = handoff_policy, handoff_margin_frames
        if proactive_recovery and response_guard != 'viable':
            raise ValueError('proactive recovery requires a viable endpoint certificate')
        if recovery_lowwater_frames not in range(0,9): raise ValueError("invalid recovery lowwater")
        candidates = tuple(bridge_gap_candidates)
        if (not candidates or candidates[0] not in {4,8,12,16} or tuple(sorted(set(candidates))) != candidates
                or any(type(g) is not int or g not in {4, 8, 12, 16, 24, 32} for g in candidates)):
            raise ValueError('bridge candidates must be increasing integer frame counts in{4,8,12,16,24,32}, starting at4/8/12/16')
        if candidates != (16,) and getattr(fd, 'bridge_backend', 'analytic') != 'analytic':
            raise ValueError('adaptive gaps require the CPU analytic backend')
        self.bridge_gap_candidates = candidates
        self.recovery_lowwater_frames = recovery_lowwater_frames
        self.proactive_recovery = proactive_recovery
        self.bridge_pool = ThreadPoolExecutor(1, thread_name_prefix='motion-bridge-cpu')
        self.recovery_certificate = None
        self.response_guard = response_guard
        self.recovering = None
        self.guard_pool = ThreadPoolExecutor(1, thread_name_prefix='motion-guard')
        self.fd, self.provider, self.mode = fd, provider, mode
        self.clock = clock or time.monotonic
        self.handoff = ContentHandoff(initial_history)
        self.control = _CompatControlView(self)
        self.fd_pool = ThreadPoolExecutor(1, thread_name_prefix='motion-executor')
        self.t2m_pool = ThreadPoolExecutor(1, thread_name_prefix='motion-planner')
        self.goals = []
        self.fast = self.bridging = self.settling_job = None
        self.ready_bridge = self.ready_settle = self.ready_persistent = None
        self.pending_buffer = []
        self.errors, self.trace = [], []
        self.max_packets, self.max_bridge_retries = max_packets, max_bridge_retries
        self.bridge_reserve_frames = bridge_reserve_frames
        self.response_prefetch_frames = max(response_prefetch_frames, bridge_reserve_frames)
        self.settle_prefetch_frames = settle_prefetch_frames
        self.bridge_retries = self.packets = self.completions = self.underruns = 0
        self.last_rejected_anchor = None
        self.error_state = False
        self.text, self.seed, self.task_kind = '', 0, None
        self.once, self.stop_after = True, False
        self.command_start = len(self.handoff.played)
        self.monitor = None
        self.dwell = PhysicalDwellMonitor()
        self.raw_goal = None
        self.response_settle_requested = False
        self.response_waiting_for_target = False
        self.bridge_disabled = False
        self.closed = False
        self.last_progress_forecast = None
        self.recovery_certificate = None

    def _record(self, event, **kw):
        self.trace.append(dict(event=event, revision=self.handoff.revision,
                               at=self.clock(), cursor=len(self.handoff.played), **kw))

    def command(self, text, once=True, seed=0, stopping=False, task_kind=None):
        if self.closed:
            raise RuntimeError('loop closed')
        if not text or not text.strip():
            raise ValueError('empty command')
        if task_kind is not None and not once:
            raise ValueError('finite task monitor requires once=True')
        monitor = make_task_monitor(task_kind)
        rev = self.handoff.command()
        self.text, self.once, self.seed = text, once, seed
        self.stop_after, self.task_kind = stopping, task_kind
        self.command_start = len(self.handoff.played)
        self.pending_buffer.clear()
        for job in (self.bridging, self.settling_job, self.recovering):
            if job is not None:
                job['future'].cancel()
        for _, fut in self.goals:
            fut.cancel()
        self.goals.clear()
        self.raw_goal = self.bridging = self.settling_job = self.recovering = None
        self.ready_bridge = self.ready_settle = self.ready_persistent = None
        self.bridge_retries = self.packets = 0
        self.last_rejected_anchor = None
        self.error_state = self.response_settle_requested = self.bridge_disabled = False
        self.response_waiting_for_target = False
        self.monitor = monitor
        self.last_progress_forecast = None
        self.recovery_certificate = None
        self.dwell = PhysicalDwellMonitor()
        if self.handoff.played:
            self.dwell.observe(self.handoff.played[-1])
        self._record('command', text=text, once=once, task_kind=task_kind, mode=self.mode)
        if not stopping and self.mode != 'FD_only' and self.provider is not None:
            self.goals.append((rev, self.t2m_pool.submit(self.provider.generate, text, seed)))
        return rev

    def stop(self, seed=0):
        return self.command('a person slows down, stops, and stands still.', seed=seed,
                            stopping=True, task_kind='stop')

    def cancel(self):
        self.handoff.cancel()
        self.pending_buffer.clear()
        for job in (self.bridging, self.settling_job, self.recovering):
            if job is not None:
                job['future'].cancel()
        for _, future in self.goals:
            future.cancel()
        self.goals.clear()
        self.raw_goal = self.bridging = self.settling_job = self.recovering = None
        self.ready_bridge = self.ready_settle = self.ready_persistent = None
        self.monitor = None
        self.recovery_certificate = None
        self.error_state = False
        self.response_waiting_for_target = False
        self._record('emergency_cancel')

    def _compute_bridge_worker(self, anchor_history, goal_clip, text, seed, start_frame,
                               verified_prefix, command_prefix=(), task_kind=None):
        if goal_clip.fps != 20:
            raise ValueError('provider must supply native 20fps target')
        suffix = Clip(goal_clip.frames[start_frame:], goal_clip.text, goal_clip.fps, goal_clip.provider)
        import time
        reports = []
        for gap in self.bridge_gap_candidates:
            begin = time.monotonic()
            if gap == 16:
                bridge, tail = self.fd.bridge(anchor_history, suffix, text, seed)
            else:
                bridge, tail = self.fd.bridge(anchor_history, suffix, text, seed, analytic_gap_frames=gap)
            audit = verify_bridge_seam(anchor_history, bridge, tail, source_goal=goal_clip,
                                       target_start=start_frame)
            if task_kind not in {None, 'stop'}:
                projected = make_task_monitor(task_kind)
                for frame in tuple(command_prefix) + tuple(bridge) + tuple(tail):
                    projected.observe(frame)
                audit['checks']['projected_order_exact_once'] = monitor_events_satisfied(projected)
                audit['projected_events'] = monitor_events_list(projected)
                audit['passed'] = all(audit['checks'].values())
            reports.append(dict(gap_frames=gap, passed=audit['passed'], checks=dict(audit['checks']),
                                compute_s=time.monotonic()-begin))
            audit['bridge_gap_search'] = list(reports)
            if audit['passed']:
                break
        return tuple(bridge), tuple(tail), audit, start_frame, verified_prefix

    def _forecast(self):
        return tuple(self.handoff.played) + tuple(self.pending_buffer)

    def _reservation(self, history, kind):
        return dict(revision=self.handoff.revision, anchor=len(history),
                    prefix_digest=digest(history[-13:]), kind=kind, launched_at=self.clock())

    def _fail(self, stage, exc):
        self.errors.append(dict(stage=stage, error=repr(exc), revision=self.handoff.revision))
        self.error_state = True
        self._record('error', stage=stage, error=repr(exc))

    def _finish(self, event='execution_completed'):
        self.handoff.phase = 'COMPLETE'
        self.pending_buffer.clear()
        self.completions += 1
        self.raw_goal = self.ready_bridge = None
        self._record(event, mode=self.mode)

    def _observe(self, frame):
        self.dwell.observe(frame)
        if self.monitor is not None:
            self.monitor.observe(frame)

    def _complete_now(self):
        return self.once and (monitor_is_complete(self.monitor) if self.monitor is not None
                              else self.dwell.is_complete)

    def _try_commit(self):
        job = self.ready_bridge
        if job is not None:
            cursor = len(self.handoff.played)
            if job['revision'] != self.handoff.revision or self.handoff.phase != 'RESPONDING':
                self.ready_bridge = None
            elif cursor > job['anchor']:
                self._record('stale_anchor_bridge_discarded', bridge_anchor=job['anchor'], actual_anchor=cursor)
                self.ready_bridge = None
            elif cursor == job['anchor']:
                self.ready_bridge = None
                if digest(self.handoff.played[-13:]) != job['prefix_digest']:
                    self._record('stale_anchor_bridge_discarded', reason='played_prefix_changed')
                    return
                if digest(job['goal'].frames) != job['source_digest']:
                    self._fail('source_target_changed', ValueError('original target changed during bridge computation'))
                    return
                bridge, tail, audit, start, verified = job['result']
                try:
                    req = self.handoff.prepare(job['revision'], job['goal'], start,
                                               verified_consumed_prefix=verified)
                    ok = self.handoff.commit_bridge(req, bridge, placed_tail=tail,
                                                    seam_review_passed=audit['passed'])
                    if ok:
                        # Only now may unplayed speculation beyond the reserved anchor be superseded.
                        self.pending_buffer.clear()
                        self.raw_goal = None
                        self.response_waiting_for_target = False
                        self._record('bridge_committed', anchor=req.anchor, bridge_frames=len(bridge),
                                     target_frames=len(tail), target_start_frame=start,
                                     verified_consumed_prefix=verified, audit=audit,
                                     anchor_digest=job['prefix_digest'], source_digest=job['source_digest'],
                                     compute_wall_s=job['finished_at'] - job['launched_at'])
                except Exception as exc:
                    self._fail('bridge_commit', exc)
        job = self.ready_settle
        if job is not None:
            cursor = len(self.handoff.played)
            if job['revision'] != self.handoff.revision:
                self.ready_settle = None
            elif cursor > job['anchor']:
                self._record('stale_settle_discarded')
                self.ready_settle = None
                self.response_settle_requested = False
            elif cursor == job['anchor'] and self.handoff.phase in {'RESPONDING', 'AWAIT_SETTLE'}:
                self.ready_settle = None
                if digest(self.handoff.played[-13:]) != job['prefix_digest']:
                    self._record('stale_settle_discarded', reason='played_prefix_changed')
                    self.response_settle_requested = False
                    return
                self.handoff.phase = 'AWAIT_SETTLE'
                self.pending_buffer = list(job['frames'])
                self._record('settle_packet_ready', frames=len(job['frames']), anchor=cursor,
                             compute_wall_s=job['finished_at'] - job['launched_at'])

    def _dispatch_settle(self, history, kind):
        if len(history) < 13:
            return
        job = self._reservation(history, kind)
        if hasattr(self.fd, 'settle'):
            future = self.fd_pool.submit(self.fd.settle, tuple(history[-13:]), self.seed)
        else:
            future = self.fd_pool.submit(getattr(self.fd, 'react', self.fd), history,
                                         SETTLE_TEXT, self.seed + 10000)
        job['future'] = future
        self.settling_job = job
        self._record('settle_dispatched', anchor=job['anchor'], kind=kind)

    def _react_worker(self, history, text, seed, revision, goal):
        import inspect
        current = lambda: revision == self.handoff.revision and not self.closed
        if self.mode == 'soft_future_v1' and hasattr(self.fd, 'react_guided'):
            return self.fd.react_guided(history, text, seed, goal,
                                        str(revision) if goal is not None else None, 0,
                                        is_current=current)
        fn = getattr(self.fd, 'react', self.fd)
        kw = dict(is_current=current) if 'is_current' in inspect.signature(fn).parameters else {}
        frames = tuple(fn(history, text, seed, **kw))
        if self.response_guard != 'viable':
            return frames
        return self._screen_viable_response(history, frames, revision)

    def _screen_viable_response(self, history, frames, revision):
        # Only CPU analytic operations; a valid current prefix alone is insufficient.
        prefix = tuple(history[self.command_start:])
        attempts = []
        for n in range(len(frames), -1, -1):
            if revision != self.handoff.revision or self.closed:
                return dict(frames=(), certificate=None, viability=dict(stale=True))
            accepted = tuple(frames[:n])
            if not self._event_prefix_audit(prefix + accepted)['passed']:
                attempts.append(dict(frames=n, reason='event_prefix'))
                continue
            brake, audit = self._compute_recovery_worker(tuple(history) + accepted, prefix + accepted)
            attempts.append(dict(frames=n, passed=audit['passed'], checks=audit['checks']))
            if audit['passed']:
                endpoint = tuple(history) + accepted
                certificate = dict(revision=revision, anchor=len(endpoint),
                                   prefix_digest=digest(endpoint[-13:]), frames=brake, audit=audit)
                return dict(frames=accepted, certificate=certificate,
                            viability=dict(accepted=n, proposed=len(frames), attempts=attempts))
        return dict(frames=(), certificate=None,
                    viability=dict(accepted=0, proposed=len(frames), attempts=attempts))

    def _extend_certified_service(self):
        if (not self.proactive_recovery or self.handoff.phase != 'RESPONDING'
                or self.error_state or self.response_settle_requested
                or len(self.pending_buffer) > self.recovery_lowwater_frames or self.fast is None
                or self.fast['future'].done()):
            return
        c = self.recovery_certificate
        forecast = self._forecast()
        if (c is not None and c['audit']['passed'] and c['frames']
                and c['revision'] == self.handoff.revision
                and c['anchor'] == len(forecast)
                and c['prefix_digest'] == digest(forecast[-13:])):
            self.pending_buffer.extend(c['frames'])
            self.recovery_certificate = None
            self._record('proactive_recovery_extended', anchor=c['anchor'],
                         frames=len(c['frames']), audit=c['audit'])

    def _can_await_target(self):
        return (self._target_outstanding() or any(
            rev == self.handoff.revision and not future.cancelled()
            for rev, future in self.goals))

    def _admit_persistent_continuation(self, job):
        frames = tuple(job['frames'])
        forecast = tuple(self.handoff.played) + frames
        certificate = job.get('viability_certificate')
        valid = (certificate is not None and certificate['revision'] == self.handoff.revision
                 and certificate['audit']['passed'] and certificate['frames']
                 and certificate['anchor'] == len(forecast)
                 and certificate['prefix_digest'] == digest(forecast[-13:]))
        self.pending_buffer.extend(frames)
        self.recovery_certificate = certificate if valid and frames else None
        if valid and not frames:
            self.pending_buffer.extend(certificate['frames'])
            self._record('persistent_endpoint_brake_committed', audit=certificate['audit'])
        elif frames:
            self._record('persistent_endpoint_certificate_retained', valid=bool(valid),
                         anchor=len(forecast))

    def _target_outstanding(self):
        return self.raw_goal is not None or self.bridging is not None or self.ready_bridge is not None

    def _event_prefix_audit(self, frames):
        if self.task_kind in {None, 'stop'}:
            return dict(passed=True, observed=[], expected=[])
        monitor = make_task_monitor(self.task_kind)
        for frame in frames:
            monitor.observe(frame)
        observed = [e['event'] for e in monitor_events_list(monitor)]
        expected = getattr(monitor, 'expected', None)
        return dict(passed=expected is None or observed == expected[:len(observed)],
                    observed=observed, expected=expected)

    def _compute_recovery_worker(self, history, command_prefix):
        # Finite checked motion, never an invented repeated display frame.
        frames = tuple(self.fd.settle(tuple(history[-13:]), self.seed))
        split = len(frames) - min(6, max(2, len(frames) // 4))
        audit = verify_bridge_seam(history[-13:], frames[:split], frames[split:], physical_only=True)
        audit['checks']['native_joints_consistent'] = verify_native_joints(tuple(history[-13:]) + frames)
        audit['checks']['event_prefix_consistent'] = self._event_prefix_audit(tuple(command_prefix) + frames)['passed']
        audit['passed'] = all(audit['checks'].values())
        return frames, audit

    def pump(self):
        if self.error_state or self.handoff.phase in {'IDLE', 'HOLD', 'COMPLETE'}:
            return
        self._extend_certified_service()
        for rev, future in tuple(self.goals):
            if not future.done():
                continue
            self.goals.remove((rev, future))
            try:
                goal = future.result()
                if rev != self.handoff.revision or self.handoff.phase != 'RESPONDING' or self.response_settle_requested:
                    self._record('stale_goal_rejected')
                    continue
                if goal.fps != 20 or len(goal.frames) < 13 or not verify_native_joints(goal.frames):
                    raise ValueError('provider target violates native20fps motion contract')
                if self.task_kind not in {None, 'stop'}:
                    monitor = make_task_monitor(self.task_kind)
                    for frame in goal.frames:
                        monitor.observe(frame)
                    if not monitor_events_satisfied(monitor):
                        raise ValueError('provider target lacks required ordered task events')
                self.raw_goal = goal
                self._record('target_ready', frames=len(goal.frames), provider=goal.provider,
                             source_digest=digest(goal.frames))
            except Exception as exc:
                self.errors.append(dict(stage='T2M', revision=rev, error=repr(exc)))
                self._record('target_contract_rejected', error=repr(exc))
                if rev == self.handoff.revision and self.mode == 'wait_T2M':
                    self.error_state = True

        if self.response_waiting_for_target and not self._can_await_target():
            self._fail('no_admissible_continuation', ValueError('no viable response or independent target remains'))
            return

        if self.fast is not None and self.fast['future'].done():
            job, self.fast = self.fast, None
            try:
                frames = job['future'].result()
                screened = frames if isinstance(frames, dict) and 'viability' in frames else None
                if screened is not None:
                    frames = screened['frames']
                if isinstance(frames, tuple) and len(frames) == 2 and isinstance(frames[1], dict):
                    frames = frames[0]
                forecast = self._forecast()
                if (job['revision'] == self.handoff.revision and job['kind'] == 'persistent'
                        and self.handoff.phase in {'EXECUTING', 'AWAIT_SETTLE'}):
                    job['frames'] = tuple(frames)
                    # Preserve the endpoint certificate from the same screened result.
                    # Its anchor includes the accepted continuation, not only source end.
                    job['viability_certificate'] = screened['certificate'] if screened is not None else None
                    job['viability_screening'] = screened['viability'] if screened is not None else None
                    self.ready_persistent = job
                elif (job['revision'] == self.handoff.revision and self.handoff.phase == 'RESPONDING'
                        and len(forecast) == job['anchor'] and digest(forecast[-13:]) == job['prefix_digest']):
                    prefix = forecast[self.command_start:]
                    guard = (dict(passed=True) if self.response_guard == 'off' else
                             self._event_prefix_audit(prefix + tuple(frames)))
                    if screened is not None:
                        certificate = screened['certificate']
                        if not frames:
                            certificate = certificate or self.recovery_certificate
                            if (certificate is not None and certificate['revision'] == self.handoff.revision
                                    and certificate['anchor'] == len(forecast)
                                    and certificate['prefix_digest'] == digest(forecast[-13:])):
                                self.pending_buffer.extend(certificate['frames'])
                                self.recovery_certificate = None
                                self._record('viability_brake_committed', audit=certificate['audit'],
                                             screening=screened['viability'])
                            elif self.mode == 'async_content_handoff' and self._can_await_target():
                                # No safe response is an admission failure, not permission to
                                # kill an independent target that can still bridge this history.
                                self.response_waiting_for_target = True
                                self._record('response_blocked_awaiting_target', screening=screened['viability'])
                            else:
                                self._fail('viability_no_recovery', ValueError(str(screened['viability'])))
                        else:
                            self.pending_buffer.extend(frames)
                            self.recovery_certificate = certificate
                            self._record('viable_response_ready', frames=len(frames),
                                         screening=screened['viability'], anchor=job['anchor'])
                        if len(frames) != screened['viability'].get('proposed', len(frames)) and hasattr(self.fd, 'session'):
                            self.fd.session = None
                    elif self.response_guard == 'off' or guard['passed']:
                        self.pending_buffer.extend(frames)
                        self._record('reaction_packet_ready', frames=len(frames), anchor=job['anchor'],
                                     compute_wall_s=self.clock() - job['launched_at'])
                    else:
                        self._record('response_packet_rejected', frames=len(frames), audit=guard,
                                     policy=self.response_guard, anchor=job['anchor'])
                        if hasattr(self.fd, 'session'):
                            self.fd.session = None
                        if self.response_guard == 'brake':
                            recovery = self._reservation(forecast, 'guard_brake')
                            recovery['future'] = self.guard_pool.submit(self._compute_recovery_worker, forecast, prefix)
                            self.recovering = recovery
            except Exception as exc:
                if job['revision'] == self.handoff.revision:
                    self._fail('FD_react', exc)

        if self.recovering is not None and self.recovering['future'].done():
            job, self.recovering = self.recovering, None
            try:
                frames, audit = job['future'].result()
                forecast = self._forecast()
                if (job['revision'] == self.handoff.revision and self.handoff.phase == 'RESPONDING'
                        and job['anchor'] == len(forecast) and job['prefix_digest'] == digest(forecast[-13:])):
                    if audit['passed']:
                        self.pending_buffer.extend(frames)
                        self._record('guard_brake_ready', frames=len(frames), audit=audit,
                                     compute_wall_s=self.clock() - job['launched_at'])
                    else:
                        self._fail('guard_brake_infeasible', ValueError(str(audit)))
            except Exception as exc:
                if job['revision'] == self.handoff.revision:
                    self._fail('guard_brake', exc)

        if self.bridging is not None and self.bridging['future'].done():
            job, self.bridging = self.bridging, None
            try:
                result = job['future'].result()
                if job['revision'] == self.handoff.revision and not self.response_settle_requested:
                    job.update(result=result, finished_at=self.clock())
                    if result[2]['passed']:
                        self.ready_bridge = job
                        self._record('bridge_ready', anchor=job['anchor'])
                    else:
                        self.bridge_retries += 1
                        self.last_rejected_anchor = job['anchor']
                        self._record('bridge_seam_rejected', retry=self.bridge_retries, audit=result[2])
                        if self.bridge_retries >= self.max_bridge_retries:
                            self.bridge_disabled = True
                            self.raw_goal = None
                            self._record('bridge_retry_budget_exhausted', fallback='continue_FD_without_accepting_target')
                            if self.mode == 'wait_T2M':
                                self._fail('bridge_infeasible', ValueError('no accepted target at the stationary anchor'))
            except Exception as exc:
                if job['revision'] == self.handoff.revision:
                    self._fail('bridge', exc)

        if self.settling_job is not None and self.settling_job['future'].done():
            job, self.settling_job = self.settling_job, None
            try:
                frames = tuple(job['future'].result())
                if job['revision'] == self.handoff.revision:
                    if not frames or not all(isinstance(f, Frame) for f in frames):
                        raise ValueError('settle worker returned no valid motion')
                    if not verify_native_joints(tuple(job['history']) + frames):
                        raise ValueError('settle native/joint inconsistency')
                    split = len(frames) - min(6, max(2, len(frames) // 4))
                    settle_audit = verify_bridge_seam(job['history'], frames[:split], frames[split:], physical_only=True)
                    if not settle_audit['passed']:
                        raise ValueError(f'settle physical gate rejected: {settle_audit}')
                    job.update(frames=frames, finished_at=self.clock(), audit=settle_audit)
                    self.ready_settle = job
            except Exception as exc:
                if job['revision'] == self.handoff.revision:
                    self._fail('FD_settle', exc)
        self._try_commit()
        if self.error_state:
            return
        if (self.response_waiting_for_target and not self.pending_buffer
                and self.bridging is None and self.ready_bridge is None
                and self.last_rejected_anchor == len(self.handoff.played)):
            self._fail('no_admissible_continuation', ValueError('response and stationary-anchor target bridge both rejected'))
            return

        phase = self.handoff.phase
        # Prefetch settling before the authoritative target reaches its last frame.
        if (self.once and phase == 'EXECUTING' and len(self.handoff.queue) <= self.settle_prefetch_frames
                and self.settling_job is None and self.ready_settle is None):
            future_history = tuple(self.handoff.played) + tuple(item[2] for item in self.handoff.queue)
            self._dispatch_settle(future_history, 'target_end')
            if self.settling_job is not None:
                self.settling_job['history'] = tuple(future_history[-13:])

        if (not self.once and phase == 'EXECUTING' and len(self.handoff.queue) <= self.settle_prefetch_frames
                and self.fast is None and self.ready_persistent is None):
            future_history = tuple(self.handoff.played) + tuple(item[2] for item in self.handoff.queue)
            job = self._reservation(future_history, 'persistent')
            job['future'] = self.fd_pool.submit(self._react_worker, future_history, self.text, self.seed,
                                                self.handoff.revision, None)
            self.fast = job
            self._record('persistent_continuation_dispatched', anchor=job['anchor'])

        if phase == 'AWAIT_SETTLE' and self.settling_job is None and self.ready_settle is None and not self.pending_buffer:
            if not self.once:
                # A persistent command resumes streaming after its finite planned segment.
                self.handoff.phase = 'RESPONDING'
                self.raw_goal = None
                if self.ready_persistent is not None:
                    job, self.ready_persistent = self.ready_persistent, None
                    if (job['revision'] == self.handoff.revision and job['anchor'] == len(self.handoff.played)
                            and job['prefix_digest'] == digest(self.handoff.played[-13:])):
                        self._admit_persistent_continuation(job)
                self._record('persistent_stream_resumed')
            else:
                self._dispatch_settle(tuple(self.handoff.played), 'settle_more')
                if self.settling_job is not None:
                    self.settling_job['history'] = tuple(self.handoff.played[-13:])

        if self.handoff.phase != 'RESPONDING':
            return
        forecast = self._forecast()
        if (self.once and self.monitor is not None and self.pending_buffer and not self.response_settle_requested
                and self.last_progress_forecast != (self.handoff.revision, len(forecast))):
            self.last_progress_forecast = (self.handoff.revision, len(forecast))
            projected = make_task_monitor(self.task_kind)
            for frame in forecast[self.command_start:]:
                projected.observe(frame)
            if (monitor_events_satisfied(projected)
                    and not (self.handoff_policy == 'eager' and self._target_outstanding())):
                self.response_settle_requested = True
                self.raw_goal = self.ready_bridge = None
                self._dispatch_settle(forecast, 'response_completed')
                if self.settling_job is not None:
                    self.settling_job['history'] = tuple(forecast[-13:])
        if self.response_settle_requested:
            return

        # Reserve a future prefix already present in the response buffer. Playback is never flushed here.
        eager = self.handoff_policy == 'eager'
        enough_buffer = eager or len(self.pending_buffer) >= self.bridge_reserve_frames or self.mode == 'wait_T2M'
        if (not self.bridge_disabled and self.mode in {'wait_T2M', 'async_content_handoff'} and self.raw_goal is not None
                and self.bridging is None and self.ready_bridge is None and (eager or self.fast is None) and self.recovering is None
                and enough_buffer and len(forecast) >= 13
                and (min(len(forecast),len(self.handoff.played)+self.handoff_margin_frames) if eager
                     else len(forecast)) != self.last_rejected_anchor):
            if eager:
                # Reserve only the existing short prefix; in-flight FD cannot postpone a ready target.
                count = min(len(self.pending_buffer), self.handoff_margin_frames)
                forecast = forecast[:len(self.handoff.played) + count]
            played_at_anchor = forecast[self.command_start:]
            progress = verified_event_progress_start(played_at_anchor, self.raw_goal, self.task_kind)
            job = self._reservation(forecast, 'bridge')
            job.update(goal=self.raw_goal, source_digest=digest(self.raw_goal.frames))
            job['future'] = (self.bridge_pool if eager else self.fd_pool).submit(self._compute_bridge_worker, tuple(forecast[-13:]),
                                                self.raw_goal, self.text, self.seed,
                                                progress['start_frame'], progress['verified_consumed_prefix'],
                                                played_at_anchor, self.task_kind)
            self.bridging = job
            self._record('bridge_dispatched', anchor=job['anchor'], buffered=len(self.pending_buffer),
                         progress=progress)

        if (not self.response_waiting_for_target and self.fast is None and self.recovering is None and len(self.pending_buffer) < self.response_prefetch_frames
                and not (self.mode == 'wait_T2M')):
            if self.once and self.packets >= self.max_packets:
                self._fail('bounded_incomplete', ValueError('response packet budget exhausted'))
                return
            # Once a ready bridge is buffered, no additional response work is necessary.
            if self.ready_bridge is None:
                forecast = self._forecast()
                job = self._reservation(forecast, 'response')
                self.packets += 1
                job['future'] = self.fd_pool.submit(self._react_worker, forecast, self.text, self.seed,
                                                    self.handoff.revision, self.raw_goal)
                self.fast = job

    def play(self, n=1):
        out = []
        for _ in range(n):
            if self.error_state:
                break
            self._try_commit()
            phase = self.handoff.phase
            if phase == 'RESPONDING':
                if not self.pending_buffer:
                    self.underruns += 1
                    self._record('buffer_underrun')
                    break
                frame = self.pending_buffer.pop(0)
                if not self.handoff.emit_response(self.handoff.revision, frame):
                    break
                out.append(frame)
                self._observe(frame)
                if (self.monitor is not None and self._complete_now()
                        and not (self.handoff_policy == 'eager' and self._target_outstanding())):
                    self._finish('execution_completed_in_response')
                    break
            elif phase == 'EXECUTING':
                frame = self.handoff.tick()
                if frame is None:
                    break
                out.append(frame)
                self._observe(frame)
            elif phase == 'AWAIT_SETTLE':
                if not self.pending_buffer:
                    self.underruns += 1
                    self._record('settle_underrun')
                    break
                frame = self.pending_buffer.pop(0)
                self._observe(frame)
                done = self._complete_now()
                self.handoff.emit_settle(self.handoff.revision, frame, ordered_event_and_physical_dwell=done)
                out.append(frame)
                if done:
                    self.pending_buffer.clear()
                    self.completions += 1
                    self._record('execution_completed', mode=self.mode)
                    break
            else:
                break
            self._try_commit()
        return tuple(out)

    def close(self):
        if not self.closed:
            self.cancel()
            self.closed = True
            self.fd_pool.shutdown(wait=True, cancel_futures=True)
            self.t2m_pool.shutdown(wait=True, cancel_futures=True)
            self.guard_pool.shutdown(wait=True, cancel_futures=True)
            self.bridge_pool.shutdown(wait=True, cancel_futures=True)
