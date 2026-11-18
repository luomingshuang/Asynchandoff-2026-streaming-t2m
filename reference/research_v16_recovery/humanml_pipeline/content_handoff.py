"""Versioned content ownership with independent verification against the source target."""
from dataclasses import dataclass
from .contracts import Clip, Frame, digest
from .motion_integrity import verify_target_content


@dataclass(frozen=True)
class HandoffRequest:
    revision: int
    anchor: int
    prefix_digest: str
    target_digest: str
    start: int


class ContentHandoff:
    def __init__(self, history=()):
        self.played = list(history)
        self.revision = 0
        self.target = None
        self.queue = []
        self.phase = 'IDLE'
        self.trace = []

    def command(self):
        self.revision += 1
        self.target = None
        self.queue.clear()
        self.phase = 'RESPONDING'
        return self.revision

    def cancel(self):
        self.revision += 1
        self.target = None
        self.queue.clear()
        self.phase = 'HOLD'

    def emit_response(self, revision, frame):
        if revision != self.revision or self.phase != 'RESPONDING':
            return False
        self.played.append(frame)
        self.trace.append(dict(kind='FD_response', revision=revision))
        return True

    def prepare(self, revision, target: Clip, start=0, *, verified_consumed_prefix=False):
        if revision != self.revision or self.phase != 'RESPONDING':
            raise ValueError('stale plan')
        if target.fps != 20 or not 0 <= start < len(target.frames):
            raise ValueError('invalid native target/start')
        if start and not verified_consumed_prefix:
            raise ValueError('cannot skip target prefix using pose match alone')
        self.target = target  # Always the original source clip, never a worker-produced tail.
        return HandoffRequest(revision, len(self.played), digest(self.played[-13:]),
                              digest(target.frames), start)

    def commit_bridge(self, request, bridge, *, seam_review_passed=False, placed_tail=None):
        if request.revision != self.revision or self.phase != 'RESPONDING':
            return False
        if request.anchor != len(self.played) or request.prefix_digest != digest(self.played[-13:]):
            return False
        if self.target is None or request.target_digest != digest(self.target.frames):
            return False
        if not seam_review_passed:
            raise ValueError('bridge quality not accepted; response must continue')
        bridge = tuple(bridge)
        if not bridge or not all(isinstance(f, Frame) for f in bridge):
            raise ValueError('explicit nonempty bridge required')
        source = self.target.frames[request.start:]
        tail = source if placed_tail is None else tuple(placed_tail)
        if not verify_target_content(source, tail)['passed']:
            raise ValueError('worker tail violates original target content/SE(2) ownership')
        self.queue = [('FD_bridge', None, f) for f in bridge]
        self.queue += [('T2M_content', request.start + i, f) for i, f in enumerate(tail)]
        self.phase = 'EXECUTING'
        return True

    def tick(self):
        if not self.queue:
            return None
        kind, index, frame = self.queue.pop(0)
        self.played.append(frame)
        self.trace.append(dict(kind=kind, target_index=index, revision=self.revision))
        if not self.queue:
            self.phase = 'AWAIT_SETTLE'
        return frame

    def emit_settle(self, revision, frame, *, ordered_event_and_physical_dwell=False):
        if revision != self.revision or self.phase != 'AWAIT_SETTLE':
            return False
        self.played.append(frame)
        self.trace.append(dict(kind='FD_settle', revision=revision))
        if ordered_event_and_physical_dwell:
            self.phase = 'COMPLETE'
        return True
