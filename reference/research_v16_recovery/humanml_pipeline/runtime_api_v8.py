"""Application session with the corrected initial-wait lifecycle adapter.

Async behavior delegates unchanged to the frozen v7 ExecutionSession. Waiting
suppresses initial FD output, then shares continuation and explicit stopping.
"""
from .runtime_api import ExecutionSession

class ExecutionSessionV8(ExecutionSession):
    def tick(self):
        out=super().tick()
        if self.loop.mode=='wait_T2M' and self.loop.handoff.phase in {'EXECUTING','AWAIT_SETTLE'}:
            self.loop.mode='async_content_handoff'
            self.loop._record('waiting_initial_handoff_completed',continuation='shared_persistent_lifecycle')
        return out

    def stop(self,**kwargs):
        if self.loop.mode=='wait_T2M':
            self.loop.mode='async_content_handoff'
            self.loop._record('waiting_stop_adapter_enabled')
        return super().stop(**kwargs)
