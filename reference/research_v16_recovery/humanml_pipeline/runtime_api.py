"""Application-facing execution session. Inject independently owned FD/provider roles.
Defaults to the shared content-authoritative loop with reserved playback anchors;
retains legacy_v1=True option for historical ProgressFDLoop reproduction.
Only tick() commits newly generated frames; no duplicated fallback frames or hidden waiting.
"""
import time
import math
from .content_handoff_loop import ContentHandoffLoop
from .progress_fd_loop import ProgressFDLoop


class ExecutionSession:
    def __init__(
        self,
        fd,
        provider,
        mode='async_content_handoff',
        max_packets=96,
        clock=time.monotonic,
        initial_history=(),
        *,
        legacy_v1=False,
        loop_options=None,
    ):
        if legacy_v1:
            v1_mode = 'async_progress' if mode == 'async_content_handoff' else mode
            self.loop = ProgressFDLoop(fd, provider, v1_mode, max_packets)
            if initial_history:
                self.loop.control.committed.extend(initial_history)
        else:
            self.loop = ContentHandoffLoop(fd, provider, mode, initial_history=initial_history,
                                           max_packets=max_packets, clock=clock, **(loop_options or {}))
        self.clock = clock
        self.next_tick = clock() + 0.05
        self.closed = False

    def command(self, text, *, seed, task=None, once=True):
        if self.closed:
            raise RuntimeError('session closed')
        if task is not None and not once:
            raise ValueError('explicit finite task requires once=True; persistent commands use task=None')
        return self.loop.command(text, once, seed, task_kind=task)

    def stop(self, *, seed):
        if self.closed:
            raise RuntimeError('session closed')
        return self.loop.stop(seed)

    def cancel(self):
        if self.closed:
            raise RuntimeError('session closed')
        self.loop.cancel()

    def tick(self):
        if self.closed:
            raise RuntimeError('session closed')
        self.loop.pump()
        now = self.clock()
        if now < self.next_tick:
            return dict(due=False, frames=(), state=self.loop.control.snapshot())
        late = max(0.0, now - self.next_tick)
        skipped = max(0, math.floor((late + 1e-9) / 0.05))
        deadline = self.next_tick
        self.next_tick += (skipped + 1) * 0.05
        # A delayed consumer never catches up by relabelling simultaneous frames as timely.
        frames = self.loop.control.play(1)
        return dict(
            due=True,
            frames=frames,
            lateness_s=late,
            deadline=deadline,
            played_at=now,
            skipped_deadline_slots=skipped,
            underrun=not frames and self.loop.control.state in {'REACTING', 'RESPONDING', 'EXECUTING', 'AWAIT_SETTLE', 'STOPPING'},
            state=self.loop.control.snapshot(),
            execution=None if self.loop.monitor is None else self.loop.monitor.snapshot(),
        )

    def close(self):
        if not self.closed:
            self.loop.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
