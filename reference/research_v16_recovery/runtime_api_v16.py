"""Application preset for corrected persistent recovery and target-aware admission.

Import as research_v16_recovery.runtime_api_v16 from the project parent.
The independent provider returns Clip(frames, text, fps=20, provider=...).
No evaluator, test GT or metric-based candidate ranking is used by this API.
"""
from pathlib import Path
from types import MappingProxyType
from .humanml_pipeline.runtime_api_v8 import ExecutionSessionV8
from .humanml_pipeline.native_fd import NativeHumanMLFD
from .humanml_pipeline.contracts import Frame,Clip
from .humanml_pipeline.motion_integrity import recover_native_numpy

DEFAULT_LOOP_OPTIONS=MappingProxyType(dict(response_guard='viable',handoff_policy='eager',proactive_recovery=True,handoff_margin_frames=3,bridge_gap_candidates=(4,8,12,16,24,32)))

class NativeProviderAdapter:
    """Freeze a provider's values into this API's immutable native schema.

    Independently loaded packages can expose equivalent Clip/Frame classes with
    different Python identities. This conversion changes no numerical values.
    """
    def __init__(self,provider):self.provider=provider
    def generate(self,text,seed):
        goal=self.provider.generate(text,seed)
        if isinstance(goal,Clip):return goal
        return Clip(tuple(Frame(f.joints,f.native263,getattr(f,'source','provider'))
                          for f in goal.frames),goal.text,goal.fps,goal.provider)

def default_initial_history():
    """The fixed training-state initializer used in the4196-case quality protocol.

    Applications with an existing actor pass their actual observed history instead.
    The initializer is NOT a per-command or per-test-example reference prefix.
    """
    import numpy as np
    x=np.load(Path(__file__).resolve().parent/'initial_history.npz')['features']
    return tuple(Frame(j,f,'fixed_training_initializer') for j,f in zip(recover_native_numpy(x),x))

class ExecutionSessionV16(ExecutionSessionV8):
    def __init__(self,fd,provider,mode='async_content_handoff',max_packets=160,initial_history=None,*,loop_options=None,**kwargs):
        options=dict(DEFAULT_LOOP_OPTIONS)
        if loop_options is not None:options.update(loop_options)
        history=default_initial_history() if initial_history is None else tuple(initial_history)
        provider=NativeProviderAdapter(provider) if provider is not None else None
        super().__init__(fd,provider,mode=mode,max_packets=max_packets,initial_history=history,loop_options=options,**kwargs)

    def command(self,text,*,seed,task=None,once=None):
        # Arbitrary language has no certified finite completion monitor.
        # Match the measured persistent-command protocol unless a task monitor
        # is explicitly supplied; a quiet pose alone is not task completion.
        if once is None:once=task is not None
        if once and task is None:
            raise ValueError('finite completion requires an explicit task monitor; untyped commands are persistent')
        return super().command(text,seed=seed,task=task,once=once)

    def tick(self):
        out=super().tick()
        out['completion_scope']='monitored_proxy' if self.loop.monitor is not None else 'no_semantic_completion_monitor'
        return out
