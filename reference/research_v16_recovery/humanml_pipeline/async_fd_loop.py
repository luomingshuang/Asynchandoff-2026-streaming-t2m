"""FD sole-emitter runtime; T2M readiness never gates FD production.
Future motion is conditioning only: no target frames enter playback queue.
"""
from concurrent.futures import ThreadPoolExecutor
from .controller import Controller
class FDController(Controller):
 def play(self,n=1):
  with self.lock:
   draining=self.state=='DRAINING_FD'
   if draining:self.state='PLAYING_TARGET'
   result=super().play(n)
   if draining and self.state=='PLAYING_TARGET':self.state='DRAINING_FD'
   return result
class AsyncFDLoop:
 def __init__(self,fd,provider,buffer_frames=8,max_packets=48):
  self.fd=fd;self.provider=provider;self.control=FDController();self.buffer_frames=buffer_frames;self.max_packets=max_packets;self.fd_pool=ThreadPoolExecutor(1);self.t2m_pool=ThreadPoolExecutor(1);self.goals=[];self.fast=None;self.goal=None;self.goal_tag=None;self.seed=0;self.errors=[];self.packets=0;self.applied_tag=None
 def command(self,text,once=True,seed=0,stopping=False):
  rev=self.control.command(text,once,stopping);self.seed=seed;self.goal=None;self.goal_tag=None;self.applied_tag=None;self.packets=0;self.goals.append((rev,self.t2m_pool.submit(self.provider.generate,text,seed)));return rev
 def stop(self,seed=0):return self.command('a person slows down, stops, and stands still.',True,seed,True)
 def cancel(self):self.control.cancel();self.goal=None;self.goal_tag=None
 def pump(self):
  c=self.control
  for rev,f in tuple(self.goals):
   if f.done():
    self.goals.remove((rev,f))
    try:
     goal=f.result()
     if rev!=c.revision or c.state not in {'REACTING','STOPPING'}:c.record('stale_future_motion_rejected');continue
     self.goal=goal;self.goal_tag=f'revision{rev}';c.goal=goal;c.record('future_motion_ready',provider=goal.provider,frames=len(goal.frames),direct_target_playback=False)
    except Exception as e:self.errors.append(dict(stage='T2M',revision=rev,error=repr(e)));c.record('T2M_failed_FD_continues',failed_revision=rev)
  if self.fast is not None and self.fast[1].done():
   ticket,f=self.fast;self.fast=None
   try:
    frames,meta=f.result();accepted=c.accept_reaction(ticket,frames)
    if accepted:
     c.record('FD_packet',**meta)
     if meta.get('future_tag') is not None:self.applied_tag=meta['future_tag']
     if meta.get('future_horizon_consumed') and c.once:
      c.state='DRAINING_FD';c.record('FD_output_horizon_draining',semantic_completion_verified=False)
   except Exception as e:
    self.errors.append(dict(stage='FD',revision=ticket.revision,error=repr(e)))
    if ticket.revision==c.revision:c.state='ERROR';c.pending.clear();c.record('FD_execution_failure')
  if c.state in {'REACTING','STOPPING'} and len(c.pending)<self.buffer_frames and self.fast is None:
   if self.packets>=self.max_packets:c.state='ERROR';c.pending.clear();c.record('FD_packet_budget_exhausted');return
   ticket,history=c.reaction_ticket();update=self.goal if self.goal_tag!=self.applied_tag else None;self.packets+=1;self.fast=(ticket,self.fd_pool.submit(self.fd.call,history,c.text,self.seed,update,self.goal_tag))
 def close(self):
  self.cancel();self.fd_pool.shutdown(wait=True,cancel_futures=True);self.t2m_pool.shutdown(wait=True,cancel_futures=True)
