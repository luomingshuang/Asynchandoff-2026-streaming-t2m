# Independent copy of R159 execution; common fixed wall horizon; no frozen writes.
import time,traceback
import numpy as np
from research_v261_runtime_ablation.core import clone,execute
from research_v159_gpt3_full.player_guarded import Player,LateAnchor,static
def run_stream(condition,actor,query,source_future,start):
   estimate=max(16,4*query['token_length']);M=estimate+152;player=Player(initial,M);player.start(start);stats=dict(timing_events=[],T2M_ready_s=None,entry_attempt_runs=[],errors=[],exit_bridge_passed=False,source_native_exact=False,target_committed=False);source=None;source_joints=None;official_epoch_valid=True;policy=reservation_policy;mode=query['mode'];resume=refill_enabled;tail_text=query['text']if mode=='persistent'else('a person slows down, stops, and stands still.'if mode=='stop'else'a person stands still with arms relaxed at their sides.');stats['task_mode']=mode;stats['refill_enabled']=resume;stats['continuation_text']=tail_text;stats['tail_attempts']=[]
   def timed_bridge(*args,**kwargs):
    clock=time.monotonic()
    try:
     result=bridge(*args,**kwargs);stats['timing_events'].append(dict(stage='bridge_candidate',at_s=clock-start,duration_s=time.monotonic()-clock,gap=args[3]if len(args)>3 else kwargs.get('gap'),style=args[4]if len(args)>4 else kwargs.get('style'),passed=bool(result[2]['passed']),checks=result[2]['checks'],metrics=result[2]['metrics']));return result
    except BaseException:
     stats['timing_events'].append(dict(stage='bridge_error',at_s=clock-start,duration_s=time.monotonic()-clock));raise
   def timed_packet(*args,**kwargs):
    if stats['target_committed'] and not stats.get('initial_exit_compute_started'):
     if ablation_mode=='no_prefetch':
      stats['timing_events'].append(dict(stage='defer_exit_until_target_displayed',at_s=time.monotonic()-start))
      while not player.closed and (not player.owned() or player.owned()[-1]!=len(source)-1):time.sleep(.01)
     stats['initial_exit_compute_started']=True
    clock=time.monotonic()
    try:
     result=packet(*args,**kwargs);stats['timing_events'].append(dict(stage='FD_packet',at_s=clock-start,duration_s=time.monotonic()-clock,frames=len(result)));return result
    except BaseException:
     stats['timing_events'].append(dict(stage='FD_error',at_s=clock-start,duration_s=time.monotonic()-clock));raise
   def timed_response(*args,**kwargs):
    if not fast_response or not official_epoch_valid:return timed_packet(*args,**kwargs)
    clock=time.monotonic()
    frames=response_stream.step(query['text']);stats['timing_events'].append(dict(stage='official_FD_response',at_s=clock-start,duration_s=time.monotonic()-clock,frames=len(frames)));return frames
   try:
    if condition=='ours':
     # Immediate FD while the real teacher batch is running.
     while not source_future.done()and not player.closed:
      anchor,h=player.snapshot()
      try:
       p=timed_response(actor,h,query['text'],159200000+repeat*1000000+query['index']*10,8)
       if response_commit_policy=='official_post_compute'and official_epoch_valid:
        assert fast_response;anchor,h=player.snapshot()
       player.append(p,'FD',anchor=anchor,expected_history=h)
      except LateAnchor:
       stats['timing_events'].append(dict(stage='FD_response_late_anchor',at_s=time.monotonic()-start));player.reserve(8)
      while len(player.queue)>16 and not source_future.done()and not player.closed:time.sleep(.01)
     if player.closed:raise RuntimeError('Episode ended before teacher finished')
     reply=source_future.result();stats['T2M_ready_s']=reply['ready_time']-start;value=reply['results'][query['index']]
     if not value['success']:raise RuntimeError('Provider returned invalid source')
     source=np.asarray(value['features'],np.float32);source_joints=np.asarray([f.joints for f in actor._frames(source.copy())],np.float32);N=len(source);stats['source_length']=N
     for retry in range(3):
      if player.closed:break
      for prefill in range(3):
       if len(player.queue)>=policy.frames() or player.closed:break
       anchor,h=player.snapshot()
       try:
        p=timed_response(actor,h,query['text'],159200000+repeat*1000000+query['index']*10,8)
        if response_commit_policy=='official_post_compute'and official_epoch_valid:
         assert fast_response;anchor,h=player.snapshot()
        player.append(p,'FD',anchor=anchor,expected_history=h)
       except LateAnchor:
        stats['timing_events'].append(dict(stage='FD_response_late_anchor',at_s=time.monotonic()-start));player.reserve(8)
      reserve_start=time.monotonic();ahead=policy.frames();anchor,h=player.reserve(ahead);stats['timing_events'].append(dict(stage='reserve',at_s=reserve_start-start,ahead_frames=ahead,queued_frames=len(player.queue)));state={'anchor':anchor,'history':h}
      def pending(frames):
       nonlocal official_epoch_valid
       state['anchor'],state['history']=player.append(frames,'FD_pending',anchor=state['anchor'],expected_history=state['history']);official_epoch_valid=False
       stats['timing_events'].append(dict(stage='official_stream_epoch_closed',at_s=time.monotonic()-start))
      def refresh_boundary():
       nonlocal official_epoch_valid
       # The official stream is valid only while no alternate producer has committed.
       # Never reuse old latent state after a native packet changed history.
       if not official_epoch_valid:return None
       from research_v79_prefix_pruning.pruning import prefix_necessary_audit
       before_anchor,before_h=player.snapshot()
       frames=timed_response(actor,before_h,query['text'],0,4)
       anchor_now,history_now=player.snapshot()
       audit=prefix_necessary_audit(history_now,frames)
       stats['timing_events'].append(dict(stage='refresh_boundary_check',at_s=time.monotonic()-start,passed=bool(audit['passed']),audit=audit))
       if not audit['passed']:
        official_epoch_valid=False
        return None
       try:state['anchor'],state['history']=player.append(frames,'FD',anchor=anchor_now,expected_history=history_now)
       except LateAnchor:
        official_epoch_valid=False
        raise
       return state['history']
      def entry(b,t):
       state['anchor'],state['history']=player.append(tuple(b)+tuple(t),'committed',anchor=state['anchor'],expected_history=state['history'],owners=[None]*len(b)+list(range(len(t))))
       stats['timing_events'].append(dict(stage='entry_commit',at_s=time.monotonic()-start,gap_frames=len(b),queued_frames=len(player.queue),played_frames=len(player.played)));stats['target_committed']=True;stats['entry_committed_wall_s']=time.monotonic()-start;stats['source_native_exact']=bool(np.array_equal(np.asarray([f.native263 for f in t]),source))
      def outlet(frames,passed):
       stats['exit_bridge_passed']=bool(passed);stats['initial_exit_passed']=bool(passed)
       if frames:state['anchor'],state['history']=player.append(frames,'FD_outlet',anchor=state['anchor'],expected_history=state['history'])
      try:
       search_clock=time.monotonic();result=execute(actor,timed_bridge,timed_packet,source,source_joints,query['text'],159300000+repeat*1000000+query['index']*10+retry,history=h,on_pending=pending,on_entry=entry,on_exit=outlet,exit_text=tail_text if resume else query['text'],on_refresh=refresh_boundary if retry_policy=='live_refresh'else None);stats['entry_attempt_runs'].append(result['result']);observed=result['result'].get('entry_ready_compute_s');policy.observe(observed if observed is not None else time.monotonic()-search_clock)
       break # Physical exhaustion is not repeated as a new target transaction.
      except LateAnchor as exc:
       stats['errors'].append(dict(stage='late_anchor',error=str(exc)))
       if stats['target_committed']:break
       continue
      except BaseException:
       stats['errors'].append(dict(stage='handoff_exception',error=traceback.format_exc()))
       if stats['target_committed']:break
       continue
     if not stats['target_committed']:
      while not player.closed:
       if len(player.queue)>16:time.sleep(.01);continue
       anchor,h=player.snapshot()
       try:
        p=timed_response(actor,h,query['text'],159200000+repeat*1000000+query['index']*10,8)
        if response_commit_policy=='official_post_compute'and official_epoch_valid:
         assert fast_response;anchor,h=player.snapshot()
        player.append(p,'FD',anchor=anchor,expected_history=h)
       except LateAnchor:
        stats['timing_events'].append(dict(stage='FD_response_late_anchor',at_s=time.monotonic()-start));player.reserve(8)
     # Original observation keeps the same horizon. The new policy actively refills it.
     if resume and stats['target_committed']:
      from research_v79_prefix_pruning.pruning import prefix_necessary_audit
      retry_tail=0
      while not player.closed:
       if len(player.queue)>64:time.sleep(.01);continue
       anchor,h=player.snapshot();clock=time.monotonic()
       try:
        if stats['exit_bridge_passed']:
         p=timed_packet(actor,h,tail_text,184800000+query['index'],32)
         if player.closed:
          stats['tail_attempts'].append(dict(stage='deadline_before_append',at_s=time.monotonic()-start));break
         audit=prefix_necessary_audit(h,p)
         attempt=dict(stage='continuation',at_s=clock-start,seconds=time.monotonic()-clock,passed=bool(audit['passed']),audit=audit)
         stats['tail_attempts'].append(attempt)
         if audit['passed']:
          player.append(p,'FD_continuation',anchor=anchor,expected_history=h)
         else:
          stats['exit_bridge_passed']=False;actor.session=None
        else:
         fresh=timed_packet(actor,h,tail_text,184900000+query['index']*100+retry_tail,32);retry_tail+=1
         if player.closed:
          stats['tail_attempts'].append(dict(stage='deadline_before_recovery',at_s=time.monotonic()-start));break
         audit=prefix_necessary_audit(h,fresh)
         passed=bool(audit['passed'])
         stats['tail_attempts'].append(dict(stage='history_only_retry',at_s=clock-start,passed=passed,audit=audit))
         if passed:
          player.append(fresh,'FD_history_recovery',anchor=anchor,expected_history=h);stats['exit_bridge_passed']=True
         else:actor.session=None
       except LateAnchor as exc:
        stats['errors'].append(dict(stage='tail_late_anchor',error=str(exc)));actor.session=None
       except BaseException:
        stats['errors'].append(dict(stage='tail_exception',error=traceback.format_exc()));actor.session=None
     else:
      while not player.closed:time.sleep(.02)
    else:
     while not player.closed:
      if len(player.queue)>16:time.sleep(.01);continue
      anchor,h=player.snapshot()
      try:
       p=timed_response(actor,h,query['text'],159200000+repeat*1000000+query['index']*10,8)
       if response_commit_policy=='official_post_compute'and official_epoch_valid:
        assert fast_response;anchor,h=player.snapshot()
       player.append(p,'FD',anchor=anchor,expected_history=h)
      except LateAnchor:
       stats['timing_events'].append(dict(stage='FD_response_late_anchor',at_s=time.monotonic()-start));player.reserve(8)
   except BaseException:stats['errors'].append(dict(stage='runtime_exception',error=traceback.format_exc()))
   finally:player.stop()
   records=player.played;owned=[r['owner']for r in records if r['owner']is not None];stats['full_target_displayed']=bool(source is not None and owned==list(range(len(source))));stats['displayed_source_frame_count']=len(owned);stats['zero_target_frames']=len(owned)==0 if condition=='ours'else None
   times=np.asarray([r['time']for r in records]);grid=np.arange(M)*.05;idx=np.searchsorted(times,grid,side='right')-1
   actual=[initial[-1]if n<0 else records[n]['frame']for n in idx];kinds=['startup_hold'if n<0 else records[n]['kind']for n in idx];ownership=[-1 if n<0 or records[n]['owner']is None else records[n]['owner']for n in idx]
   for n,t in enumerate(grid):
    if not len(times)or t>times[-1]+.05:actual[n]=static(actual[n]);kinds[n]='measurement_tail_hold';ownership[n]=-1
   x=np.asarray([f.native263 for f in actual],np.float32);j=np.asarray([f.joints for f in actual],np.float32)
   # Serialize actual display holds without changing stored source ownership.
   for t,kind in enumerate(kinds):
    if kind in ['startup_hold','hold','reserve_hold','measurement_tail_hold']:
     x[t,:3]=0;x[t,193:259]=0
     if t:x[t-1,:3]=0;x[t-1,193:259]=0
   stats['unserved_s']=.05*sum(k in ['startup_hold','hold','reserve_hold']for k in kinds);stats['scheduler_lateness_P95_s']=float(np.percentile([r['lateness']for r in records],95))if records else None
   source_times=[r['time']for r in records if r['owner']==0];last_times=[r['time']for r in records if source is not None and r['owner']==len(source)-1];fd_times=[r['time']for r in records if r['kind']in ['FD','FD_pending']]
   stats['first_target_wall_s']=source_times[0]if source_times else None;stats['full_target_wall_s']=last_times[0]if last_times else None;stats['first_FD_response_wall_s']=fd_times[0]if fd_times else None;stats['measurement_wall_s']=time.monotonic()-start;stats['reservation_policy']='adaptive_causal'if policy.adaptive else'fixed16';stats['timing_events'].append(dict(stage='episode_end',at_s=time.monotonic()-start))
   displayed_target=[r for r in records if r['owner']is not None]
   arrays=dict(target_displayed_features=np.asarray([r['frame'].native263 for r in displayed_target],np.float32).reshape(-1,263),target_displayed_joints=np.asarray([r['frame'].joints for r in displayed_target],np.float32).reshape(-1,22,3),features=x,joints=j,wall_grid_s=grid,source_ownership=np.asarray(ownership,np.int32),kind=np.asarray(kinds,dtype='U32'),display_times=times)
   if source is not None:arrays.update(source_features=source,source_joints=source_joints)
   return arrays,stats
