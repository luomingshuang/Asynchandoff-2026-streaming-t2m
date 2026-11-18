from __future__ import annotations
from dataclasses import dataclass
import hashlib,math

@dataclass(frozen=True)
class Frame:
    joints: tuple[tuple[float,float,float],...]
    native263: tuple[float,...] | None = None
    source: str = ''
    def __post_init__(self):
        object.__setattr__(self,'joints',tuple(tuple(float(x) for x in j) for j in self.joints))
        if self.native263 is not None:object.__setattr__(self,'native263',tuple(float(x) for x in self.native263))
        if len(self.joints)!=22 or any(len(j)!=3 for j in self.joints):raise ValueError('HumanML body22 required')
        if not all(math.isfinite(x) for j in self.joints for x in j):raise ValueError('nonfinite joints')
        if self.native263 is not None and (len(self.native263)!=263 or not all(math.isfinite(x) for x in self.native263)):raise ValueError('invalid native263')

@dataclass(frozen=True)
class Clip:
    frames: tuple[Frame,...]
    text: str
    fps: float
    provider: str
    def __post_init__(self):
        object.__setattr__(self,'frames',tuple(self.frames))
        if not self.frames or self.fps<=0:raise ValueError('empty clip or invalid FPS')

@dataclass(frozen=True)
class Ticket:
    revision: int
    anchor: int
    prefix_digest: str

def digest(frames):return hashlib.sha256(repr(tuple(frames)).encode()).hexdigest()

class BridgeInfeasible(RuntimeError):
    """No candidate passed an explicit geometric screen; never hide by splicing."""
    def __init__(self,message,diagnostics=()):
        super().__init__(message);self.diagnostics=tuple(diagnostics)
