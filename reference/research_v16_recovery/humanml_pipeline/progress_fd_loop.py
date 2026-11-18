"""Three-mode loop: FD-only, wait-for-target FD, async progress-conditioned FD.
All played frames remain FD outputs. Explicit proxy completion, not horizon truncation.
"""
from concurrent.futures import ThreadPoolExecutor
from .async_fd_loop import FDController
from .execution_progress import ExecutionMonitor,align_prefix
SETTLE_TEXT='a person stands still with arms relaxed at their sides.'
class ProgressFDLoop:
 def __init__(self,fd,provider,mode,max_packets=48):
  if mode not in {'FD_only','wait_T2M','async_progress'}:raise ValueError(mode)
  self.fd=fd;self.provider=provider;self.mode=mode;self.control=FDController();self.fd_pool=ThreadPoolExecutor(1);self.t2m_pool=ThreadPoolExecutor(1);self.goals=[];self.fast=None;self.errors=[];self.max_packets=max_packets;self.packets=0;self.goal=None;self.goal_tag=None;self.applied_tag=None;self.start=0;self.seen=0;self.monitor=None;self.settling=False;self.alignment=None
 def command(self,text,once=True,seed=0,stopping=False,task_kind=None):
  c=self.control;rev=c.command(text,once,stopping);self.seed=seed;self.goal=None;self.goal_tag=None;self.applied_tag=None;self.start=len(c.committed);self.seen=self.start;self.packets=0;self.settling=False;self.alignment=None;self.monitor=ExecutionMonitor(task_kind) if task_kind else None
  if self.mode!='FD_only':self.goals.append((rev,self.t2m_pool.submit(self.provider.generate,text,seed)))
  return rev
 def stop(self,seed=0):return self.command('a person slows down, stops, and stands still.',True,seed,True,'stop')
 def cancel(self):self.control.cancel();self.goal=None;self.goal_tag=None;self.monitor=None
 def pump(self):
  c=self.control
  if self.monitor:
   for frame in c.committed[self.seen:]:
    changed=self.monitor.observe(frame)
    if changed:c.record('execution_phase',**self.monitor.snapshot())
   self.seen=len(c.committed)
   if self.monitor.phase=='complete_proxy' and c.state in {'REACTING','STOPPING'}:
    c.record('execution_proxy_completed',discarded_unplayed_future=len(c.pending),**self.monitor.snapshot());c.pending.clear();c.completions+=1;c.state='STOPPED' if c.stop_after else 'HOLD';c.goal=None
   if self.monitor.phase=='settling' and self.monitor.kind=='raise_lower' and not self.settling:
    self.settling=True;self.goal=None;self.goal_tag=None;c.record('natural_settling_requested',text=SETTLE_TEXT)
  for rev,f in tuple(self.goals):
   if not f.done():continue
   self.goals.remove((rev,f))
   try:
    goal=f.result()
    if rev!=c.revision or c.state not in {'REACTING','STOPPING'} or self.settling:c.record('stale_future_motion_rejected');continue
    self.goal=goal;self.goal_tag=f'revision{rev}';c.goal=goal
    self.alignment=align_prefix(tuple(c.committed[self.start:]),goal) if self.mode=='async_progress' else dict(start_frame=0,accepted=True,reason='wait_from_start')
    c.record('future_motion_ready',frames=len(goal.frames),direct_target_playback=False,alignment=self.alignment)
   except Exception as e:self.errors.append(dict(stage='T2M',revision=rev,error=repr(e)))
  if self.fast is not None and self.fast[1].done():
   ticket,f,phase=self.fast;self.fast=None
   try:
    frames,meta=f.result()
    if phase!=self.settling:c.record('obsolete_pre_settle_packet_rejected')
    elif c.accept_reaction(ticket,frames):
     c.record('FD_packet',**meta)
     if meta.get('future_tag') is not None:self.applied_tag=meta['future_tag']
   except Exception as e:
    self.errors.append(dict(stage='FD',error=repr(e)))
    if ticket.revision==c.revision:c.state='ERROR';c.pending.clear()
  if c.state not in {'REACTING','STOPPING'} or self.fast is not None or len(c.pending)>=8:return
  if self.mode=='wait_T2M' and self.goal is None and not self.settling:return
  if self.packets>=self.max_packets:c.state='ERROR';c.record('bounded_incomplete',monitor=None if self.monitor is None else self.monitor.snapshot());return
  ticket,history=c.reaction_ticket();update=self.goal if self.goal_tag!=self.applied_tag else None;start=0 if self.alignment is None else self.alignment['start_frame']
  # Do not send an incompatible target; FD still executes text/history.
  if self.alignment is not None and not self.alignment['accepted']:update=None
  text=SETTLE_TEXT if self.settling else c.text;seed=self.seed+10000 if self.settling else self.seed
  self.packets+=1;self.fast=(ticket,self.fd_pool.submit(self.fd.call,history,text,seed,update,self.goal_tag,start),self.settling)
 def close(self):
  self.cancel();self.fd_pool.shutdown(wait=True,cancel_futures=True);self.t2m_pool.shutdown(wait=True,cancel_futures=True)
