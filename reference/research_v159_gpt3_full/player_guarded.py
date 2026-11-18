"""Wall-clock 20Hz player. Ownership is based on actually dequeued frames."""
import time,threading,collections
import numpy as np
from research_v16_recovery.humanml_pipeline.contracts import Frame
class LateAnchor(RuntimeError):pass

def static(frame):
 x=np.asarray(frame.native263,np.float32).copy();x[:3]=0;x[193:259]=0
 return Frame(frame.joints,tuple(x),'actual_hold')
class Player:
 def __init__(self,initial,maximum_frames):
  self.initial=tuple(initial);self.maximum_frames=maximum_frames;self.lock=threading.RLock();self.queue=collections.deque();self.played=[];self.closed=False;self.started=None;self.thread=None
 def history(self):
  with self.lock:
   entries=[(f,None,'initial')for f in self.initial]+[(r['frame'],r['owner'],r['kind'])for r in self.played]+list(self.queue)
   frames=[v[0]for v in entries]
   # Only a planning/observation copy changes derivative metadata at holds;
   # original target frames in the recorder remain immutable.
   for i in range(1,len(entries)):
    if entries[i][2]in ['hold','reserve_hold']:frames[i-1]=static(frames[i-1])
   return tuple(frames)
 def reserve(self,n=8):
  with self.lock:
   if len(self.queue)<n:
    f=self.queue[-1][0]if self.queue else(self.played[-1]['frame']if self.played else self.initial[-1])
    for _ in range(n-len(self.queue)):self.queue.append((static(f),None,'reserve_hold'))
   return len(self.played)+len(self.queue),self.history()
 def snapshot(self):
  with self.lock:return len(self.played)+len(self.queue),self.history()
 def append(self,frames,kind,*,anchor,expected_history,owners=None):
  with self.lock:
   if self.closed:raise LateAnchor('Player closed')
   if frames and(not np.isfinite(np.asarray([f.joints for f in frames])).all()or not np.isfinite(np.asarray([f.native263 for f in frames])).all()):raise ValueError('Nonfinite frame rejected before playback')
   if len(self.played)>anchor:
    now=self.history()[-13:];old=expected_history[-13:]
    same=len(now)==len(old)and np.allclose(np.asarray([f.joints for f in now]),np.asarray([f.joints for f in old]),atol=1e-7,rtol=0)
    if not same:raise LateAnchor('Reserved history no longer matches actual playback')
   own=[None]*len(frames)if owners is None else owners
   for f,o in zip(frames,own):self.queue.append((f,o,kind))
   return len(self.played)+len(self.queue),self.history()
 def start(self,clock):
  self.started=clock;self.thread=threading.Thread(target=self._run,daemon=True);self.thread.start()
 def _run(self):
  deadline=self.started
  for index in range(self.maximum_frames):
   now=time.monotonic()
   if deadline>now:time.sleep(deadline-now)
   with self.lock:
    if self.closed:break
    if self.queue:f,owner,kind=self.queue.popleft()
    else:f=static(self.played[-1]['frame']if self.played else self.initial[-1]);owner=None;kind='hold'
    now=time.monotonic();self.played.append(dict(frame=f,owner=owner,kind=kind,time=now-self.started,lateness=max(0,now-deadline)))
   # No accelerated catch-up playback; wall-grid scorer will retain late holds.
   deadline=now+.05
  with self.lock:self.closed=True
 def stop(self):
  with self.lock:self.closed=True
  if self.thread:self.thread.join(2)
 def owned(self):
  with self.lock:return [r['owner']for r in self.played if r['owner']is not None]
 def sufficient_postroll(self,N):
  with self.lock:
   ids=[i for i,r in enumerate(self.played)if r['owner']==N-1]
   return bool(ids and len(self.played)-ids[-1]-1>=32)
