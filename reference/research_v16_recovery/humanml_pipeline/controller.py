"""Versioned playback control, independent of inference and network transport."""
from __future__ import annotations
from collections import deque
import threading,time
from .contracts import Frame,Clip,Ticket,digest

class Controller:
    def __init__(self,history=13,fps=20):
        self.lock=threading.RLock();self.history=history;self.fps=fps
        self.committed=[];self.pending=deque();self.revision=0;self.text='';self.state='HOLD'
        self.goal=None;self.once=True;self.stop_after=False;self.trace=[];self.underruns=0;self.completions=0
    def record(self,event,**kw):self.trace.append(dict(event=event,revision=self.revision,at=time.monotonic(),cursor=len(self.committed),**kw))
    def command(self,text,once=True,stop_after=False,carry_frames=0):
        if not text.strip():raise ValueError('empty command')
        if not isinstance(carry_frames,int) or isinstance(carry_frames,bool) or carry_frames<0:raise ValueError('carry_frames must be a nonnegative integer')
        with self.lock:
            retained=tuple(self.pending)[:carry_frames] if not stop_after else ()
            self.revision+=1;self.pending=deque(retained);self.goal=None;self.text=text;self.once=once;self.stop_after=stop_after
            self.state='STOPPING' if stop_after else 'REACTING';self.record('command',text=text,once=once,old_instruction_frames_retained=len(retained),retained_digest=digest(retained),retained_is_new_instruction_response=False)
            return self.revision
    def stop(self):return self.command('a person slows down, stops, and stands still.',once=True,stop_after=True)
    def cancel(self):
        """Emergency cancellation, not a promise of a physically smooth stop."""
        with self.lock:
            self.revision+=1;self.pending.clear();self.goal=None;self.state='HOLD';self.record('emergency_cancel')
    def reaction_ticket(self):
        with self.lock:
            if self.state not in {'REACTING','STOPPING','HANDOVER_PENDING'}:raise RuntimeError('reaction not allowed')
            tail=tuple(self.committed)+tuple(self.pending)
            return Ticket(self.revision,len(tail),digest(tail[-self.history:])),tail
    def accept_reaction(self,ticket,frames):
        with self.lock:
            tail=tuple(self.committed)+tuple(self.pending)
            if ticket.revision!=self.revision or ticket.anchor!=len(tail) or ticket.prefix_digest!=digest(tail[-self.history:]) or self.state not in {'REACTING','STOPPING','HANDOVER_PENDING'}:
                self.record('reaction_rejected');return False
            frames=tuple(frames)
            if not frames or not all(isinstance(f,Frame) for f in frames):raise ValueError('invalid reaction packet')
            self.pending.extend(frames);self.record('reaction_accepted',frames=len(frames));return True
    def goal_ready(self,revision,clip):
        with self.lock:
            if revision!=self.revision or self.state not in {'REACTING','STOPPING','HANDOVER_PENDING'}:
                self.record('stale_goal_rejected');return False
            if clip.fps!=self.fps:raise ValueError('FPS conversion must be explicit')
            self.goal=clip;self.state='HANDOVER_PENDING';self.record('goal_ready',provider=clip.provider);return True
    def bridge_ticket(self):
        with self.lock:
            if self.state!='HANDOVER_PENDING' or self.goal is None:raise RuntimeError('no goal')
            tail=tuple(self.committed)+tuple(self.pending)
            if len(tail)<self.history:raise RuntimeError('insufficient observed/predicted history')
            return Ticket(self.revision,len(tail),digest(tail[-self.history:])),tail[-self.history:],self.goal
    def accept_bridge(self,ticket,bridge,placed_goal):
        with self.lock:
            cursor=len(self.committed);tail=tuple(self.committed)+tuple(self.pending)
            if ticket.revision!=self.revision or ticket.anchor<cursor or self.goal is None or self.state!='HANDOVER_PENDING' or ticket.anchor>len(tail):
                self.record('bridge_rejected');return False
            if digest(tail[max(0,ticket.anchor-self.history):ticket.anchor])!=ticket.prefix_digest:
                self.record('bridge_prefix_changed');return False
            bridge,placed_goal=tuple(bridge),tuple(placed_goal)
            if not all(isinstance(f,Frame) for f in bridge+placed_goal):raise ValueError('invalid bridge/goal frame')
            if not bridge or len(placed_goal)!=len(self.goal.frames):raise ValueError('bridge empty or target truncated')
            # Native content, when present, must survive placement without hidden editing/skipping.
            if any(a.native263!=b.native263 for a,b in zip(placed_goal,self.goal.frames)):
                raise ValueError('target native content changed')
            keep=ticket.anchor-cursor;self.pending=deque(tuple(self.pending)[:keep]+bridge+placed_goal)
            self.state='PLAYING_TARGET';self.record('bridge_accepted',anchor=ticket.anchor,bridge_frames=len(bridge),target_frames=len(placed_goal));return True
    def play(self,n=1):
        with self.lock:
            out=[]
            for _ in range(n):
                if not self.pending:break
                f=self.pending.popleft();self.committed.append(f);out.append(f)
            if not self.pending and self.state=='PLAYING_TARGET':
                self.completions+=1;self.goal=None
                self.state='STOPPED' if self.stop_after else ('HOLD' if self.once else 'REACTING');self.record('clip_finished',semantic_completion_verified=False)
            elif not out and self.state in {'REACTING','HANDOVER_PENDING','STOPPING'}:
                self.underruns+=1;self.record('buffer_underrun')
            return tuple(out)
    def snapshot(self):
        with self.lock:return dict(revision=self.revision,state=self.state,committed=len(self.committed),pending=len(self.pending),underruns=self.underruns,completions=self.completions)
