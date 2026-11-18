"""New HumanML-only adapter. Frozen public FD; no demo runtime/postprocessing imports.
Provides streaming reaction and target generation. The default bridge is an explicit
CPU analytic kinematic construction; diffusion/learned variants remain selectable ablations.
"""
from __future__ import annotations
from asynchandoff.paths import resolve_path as _release_path
import sys,threading,math,time
from pathlib import Path
from .contracts import Clip,Frame,digest

class NativeHumanMLFD:
    def __init__(self,device='cuda',root=str(_release_path('fd', '')), *, bridge_backend='analytic', bridge_checkpoint=None):
        import torch,numpy as np
        self.torch=torch;self.np=np;self.lock=threading.RLock();self.device=torch.device(device);self.session=None
        sys.path.insert(0,root)
        from models.diffusion_forcing_wan import DiffForcingWanModel
        from models.vae_wan_1d import VAEWanModel
        from utils.motion_process import recover_joint_positions_263
        self.recover=recover_joint_positions_263
        base=Path(str(_release_path('fd_outputs', '')))
        deps=Path(str(_release_path('deps', 't5_umt5-xxl-enc-bf16')))
        self.model=DiffForcingWanModel(input_dim=4,checkpoint_path=str(deps/'models_t5_umt5-xxl-enc-bf16.pth'),tokenizer_path=str(deps/'google/umt5-xxl'),noise_steps=10)
        self.vae=VAEWanModel(input_dim=263,z_dim=4)
        self.paths=dict(model=str(base/'20251106_063218_ldf/step_step=50000.ckpt'),vae=str(base/'vae_1d_z4_step=300000.ckpt'))
        for name,net in [('model',self.model),('vae',self.vae)]:
            ck=torch.load(self.paths[name],map_location='cpu',weights_only=False);net.load_state_dict(ck['state_dict'],strict=True)
            if 'ema_state' in ck:
                params=list(net.parameters());shadows=ck['ema_state']['shadow_params']
                if len(params)!=len(shadows):raise ValueError('official EMA parameter count mismatch')
                with torch.no_grad():
                    for param,shadow in zip(params,shadows):
                        if param.shape!=shadow.shape:raise ValueError('official EMA shape mismatch')
                        param.copy_(shadow.to(param))
            net.to(self.device).eval().requires_grad_(False)
        self.vae.clear_cache();self.cfg=5.;self.steps=10
        if self.model.prediction_type!='vel' or self.model.causal:raise RuntimeError('probe requires audited bidirectional RF velocity teacher')
        if bridge_backend not in {'analytic', 'trained', 'raw_fd', 'soft'}:
            raise ValueError('invalid bridge backend')
        self.bridge_backend = bridge_backend
        self.bridge_head = None
        if bridge_backend in {'trained', 'soft'}:
            from .native_boundary_basis import KinematicBridgeHead
            default_name = 'hard_kinematic_step1000.pt' if bridge_backend == 'trained' else 'soft_envelope_step1000.pt'
            bridge_ckpt = Path(bridge_checkpoint) if bridge_checkpoint else Path(__file__).resolve().parent.parent / 'experiments/humanml_kinematic_bridge_train_v1' / default_name
            if not bridge_ckpt.is_file():
                raise FileNotFoundError(f'requested {bridge_backend} bridge checkpoint missing: {bridge_ckpt}; select analytic explicitly for no learned head')
            self.bridge_head = KinematicBridgeHead(width=128).to(self.device).eval()
            self.bridge_head.load_state_dict(torch.load(bridge_ckpt, map_location=self.device, weights_only=True)['model'])
            self.bridge_head.requires_grad_(False)
        self.runtime_configuration = dict(bridge_backend=bridge_backend, bridge_checkpoint=str(bridge_ckpt) if self.bridge_head is not None else None,
                                          FD_checkpoint=self.paths['model'], VAE_checkpoint=self.paths['vae'], cfg=self.cfg, steps=self.steps)
    def _frames(self,features,history=(),source='fd'):
        np=self.np;features=np.asarray(features,dtype=np.float32);j=self.recover(features,22)
        if history:
            # A single coordinate placement from observed history; no pose blending or trajectory repair.
            hlen=len(history);old=np.asarray([f.joints for f in history]);a=j[hlen-1,2]-j[hlen-1,1];b=old[-1,2]-old[-1,1]
            yaw=math.atan2(b[2],b[0])-math.atan2(a[2],a[0]);c,s=math.cos(yaw),math.sin(yaw)
            R=np.array([[c,0,-s],[0,1,0],[s,0,c]],dtype=np.float32);offset=old[-1,0]-j[hlen-1,0]@R.T
            j=j@R.T+offset
        return tuple(Frame(tuple(tuple(float(x) for x in q) for q in pose),tuple(float(x) for x in feat),source) for pose,feat in zip(j,features))
    def _velocity(self,raw,t,text):
        m=self.model;inp=[m.preprocess(raw)[0]];contexts=m.encode_text_with_cache([text],self.device);contexts=[u.to(m.param_dtype) for u in contexts]
        null=[u.to(m.param_dtype) for u in m.encode_text_with_cache([''],self.device)]
        v=m.model(inp,t*m.time_embedding_scale,contexts,raw.shape[1],y=None)[0]
        u=m.model(inp,t*m.time_embedding_scale,null,raw.shape[1],y=None)[0]
        return m.postprocess((u+self.cfg*(v-u))[None])
    def generate(self,text,seed,frames=81):
        torch=self.torch
        with self.lock,torch.inference_mode():
            torch.manual_seed(seed);self.vae.clear_cache();L=(frames-1)//4+1
            z=self.model.generate({'feature_length':torch.tensor([L],device=self.device),'text':[text]},num_denoise_steps=self.steps)['generated'][0]
            features=self.vae.decode(z[None])[0,:frames].float().cpu().numpy()
            return Clip(self._frames(features,source='global_fd_humanml'),text,20,'native_fd_humanml')
    def _can_resume(self,history,text,seed):
        q=self.session
        return q is not None and q['text']==text and q['seed']==seed and q['expected']==len(history) and q.get('prefix_digest')==digest(tuple(history)[-13:])
    def react(self,history,text,seed,is_current=lambda:True):
        torch=self.torch
        with self.lock,torch.inference_mode():
            if not is_current():return ()
            # Session key includes actual prefix hash on re-entry; after interruption rebuild from observed history.
            if self.session is not None and self.session.get('emitted', 0) >= 128:
                self.session = None
            if not self._can_resume(history,text,seed):
                raw=self.np.asarray([f.native263 for f in history],dtype=self.np.float32) if history else self.np.empty((0,263),dtype=self.np.float32)
                if history and any(f.native263 is None for f in history):raise ValueError('reaction adapter needs valid native263 history')
                # Keep a causal-encoder-compatible suffix; placement is derived from the actual displayed suffix.
                n=0 if not history else min(len(history),129);n=0 if n==0 else (n-1)//4*4+1
                h=tuple(history[-n:]) if n else ();raw=raw[-n:] if n else raw
                self.vae.clear_cache();known=self.vae.encode(torch.tensor(raw,device=self.device)[None]) if n else torch.empty(1,0,4,device=self.device)
                gen=torch.Generator(device='cpu').manual_seed(seed);future=torch.randn(1,160,4,generator=gen).to(self.device)
                self.session=dict(text=text,seed=seed,expected=len(history),history=h,raw=raw,known=known,x=torch.cat([known,future],1),step=0,emitted=0)
            q=self.session;H=q['known'].shape[1];j=q['emitted'];last=math.ceil((1+j/self.model.chunk_size)*self.steps)
            for step in range(q['step'],last):
                if not is_current():self.session=None;return ()
                tt=step/self.steps;end=int(self.model.chunk_size*tt)+1;start=max(0,int(self.model.chunk_size*(tt-1))+1)
                noise=(1+torch.arange(end,device=self.device)/self.model.chunk_size-tt).clamp(0,1)[None]
                t=torch.cat([torch.zeros(1,H,device=self.device),noise],1)
                v=self._velocity(q['x'][:,:H+end],t,text)
                q['x'][:,H+start:H+end]+=v[:,H+start:]/self.steps
            q['step']=last;q['emitted']+=1
            self.vae.clear_cache();decoded=self.vae.decode(q['x'][:,:H+q['emitted']])[0].float().cpu().numpy()
            # Never decode the displayed past again. Some decoder/context combinations
            # change an old prefix slightly when more latent tokens become available.
            # Reconstruct each packet from the actual native prefix supplied by playback.
            expected=1 if H==0 and j==0 else 4
            new=self._commit_decoded_packet(decoded, history, expected)
            q['expected']+=len(new);q['prefix_digest']=digest((tuple(history)+tuple(new))[-13:]);return tuple(new)
    def _commit_decoded_packet(self, decoded, history, expected):
        decoded = self.np.asarray(decoded, dtype=self.np.float32).copy()
        prefix_count = len(decoded) - expected
        if prefix_count < 0 or prefix_count > len(history):
            raise RuntimeError('decoder frame accounting is inconsistent with actual history')
        actual_prefix = tuple(history[-prefix_count:]) if prefix_count else ()
        if actual_prefix:
            decoded[:prefix_count] = self.np.asarray([f.native263 for f in actual_prefix], dtype=self.np.float32)
        placed = self._frames(decoded, actual_prefix, source='fast_fd_humanml')
        new = placed[prefix_count:]
        if len(new) != expected:
            raise RuntimeError(f'causal decoder frame accounting: {len(new)} != {expected}')
        return tuple(new)

    def _analytic_transition(self, history, goal, gap_frames=16):
        from .native_boundary_basis import decode_kinematic_gap
        if gap_frames not in {4,8,12,16,24,32}: raise ValueError("unsupported analytic gap size")
        np, torch = self.np, self.torch
        h = tuple(history[-13:])
        hf = np.asarray([f.native263 for f in h], dtype=np.float32)
        gf = np.asarray([f.native263 for f in goal.frames], dtype=np.float32)
        if len(h) != 13 or len(gf) < 13:
            raise ValueError('analytic bridge requires 13 history and target frames')
        # This branch never calls the diffusion model, the VAE, or the learned bridge head.
        with torch.inference_mode():
            mid = decode_kinematic_gap(torch.from_numpy(hf)[None], torch.from_numpy(gf[:13])[None], None,
                                       gap_frames=gap_frames, length_mode='smooth_endpoint')[0].numpy()
        frames = self._frames(np.concatenate([hf, mid, gf]), h, 'analytic_kinematic_bridge')
        # Preserve provider feature precision while constructing bridge geometry.
        tail = tuple(Frame(f.joints, original.native263, 'authoritative_T2M_content')
                     for f, original in zip(frames[13+gap_frames:], goal.frames))
        return frames[13:13+gap_frames], tail

    def bridge(self,history,goal,text,seed,gap_tokens=4,*,use_kinematic_head=True,analytic_gap_frames=16):
        if self.bridge_backend == 'analytic':
            if gap_tokens != 4:
                raise ValueError('registered analytic bridge uses 16 frames')
            return self._analytic_transition(history, goal, gap_frames=analytic_gap_frames)
        torch=self.torch
        with self.lock,torch.inference_mode():
            if any(f.native263 is None for f in tuple(history)+goal.frames):raise ValueError('native FD completion only supports validated native263 providers')
            h=tuple(history[-13:]);hf=self.np.asarray([f.native263 for f in h],dtype=self.np.float32);gf=self.np.asarray([f.native263 for f in goal.frames[:13]],dtype=self.np.float32)
            if len(h)!=13 or len(gf)!=13:raise ValueError('completion needs 13 history and 13 generated-goal frames')
            ht=torch.tensor(hf,device=self.device)[None];gt=torch.tensor(gf,device=self.device)[None]
            self.vae.clear_cache();zh=self.vae.encode(ht);self.vae.clear_cache();zg=self.vae.encode(gt);H=zh.shape[1];L=H+gap_tokens+zg.shape[1]
            gen=torch.Generator(device=self.device).manual_seed(seed+17);x=torch.randn(1,L,4,device=self.device,generator=gen);x[:,:H]=zh;x[:,H+gap_tokens:]=zg
            active=torch.zeros(1,L,dtype=torch.bool,device=self.device);active[:,H:H+gap_tokens]=True
            for i in range(self.steps):
                t=active.float()*(1-i/self.steps);v=self._velocity(x,t,text);x+=active[...,None]*v/self.steps
            assert torch.equal(x[:,:H],zh) and torch.equal(x[:,H+gap_tokens:],zg)
            self.vae.clear_cache();decoded=self.vae.decode(x)
            mid_fd=decoded[:,len(h):len(h)+gap_tokens*4].float()
            if use_kinematic_head and self.bridge_head is not None and gap_tokens*4==16:
                if self.bridge_backend == 'soft':
                    from .native_boundary_basis import decode_kinematic_gap
                    res = self.bridge_head.predict_residual(ht, mid_fd, gt)
                    middle = decode_kinematic_gap(ht, gt, res, hard_boundary=False, use_stance_velocity=False,
                                                 length_mode='history_mean')[0].float().cpu().numpy()
                else:
                    middle=self.bridge_head(ht,mid_fd,gt,use_stance_velocity=True,length_mode='smooth_endpoint')[0].float().cpu().numpy()
            else:
                middle=mid_fd[0].cpu().numpy()
            target=self.np.asarray([f.native263 for f in goal.frames],dtype=self.np.float32);combined=self.np.concatenate([hf,middle,target]);frames=self._frames(combined,h,source='kinematic_fd_bridge' if use_kinematic_head else 'zero_shot_fd_completion')
            tail=tuple(Frame(f.joints, original.native263, 'authoritative_T2M_content')
                       for f, original in zip(frames[len(h)+len(middle):], goal.frames))
            return frames[len(h):len(h)+len(middle)],tail
    def settle(self,history,seed,text='a person stands still with arms relaxed at their sides.'):
        if self.bridge_backend == 'analytic':
            from .native_boundary_basis import decode_kinematic_gap
            np, torch = self.np, self.torch
            h = tuple(history[-13:])
            hf = np.asarray([f.native263 for f in h], dtype=np.float32)
            rest = hf[-1:].copy()
            rest[:, 0:3] = 0.
            rest[:, 193:259] = 0.
            rest[:, 259:263] = 1.
            future = np.repeat(rest, 13, axis=0)
            with torch.inference_mode():
                mid = decode_kinematic_gap(torch.from_numpy(hf)[None], torch.from_numpy(future)[None], None,
                                           length_mode='history_mean')[0].numpy()
            return self._frames(np.concatenate([hf, mid, future[:6]]), h, 'analytic_settle')[13:]
        torch=self.torch
        with self.lock,torch.inference_mode():
            h=tuple(history[-13:]);hf=self.np.asarray([f.native263 for f in h],dtype=self.np.float32)
            if len(h)!=13:raise ValueError('settle requires 13 history frames')
            rest=hf[-1:].copy();rest[:,0:3]=0.0;rest[:,193:259]=0.0;rest[:,259:263]=1.0;rest_future=self.np.repeat(rest,13,axis=0)
            ht=torch.tensor(hf,device=self.device)[None];gt=torch.tensor(rest_future,device=self.device)[None]
            self.vae.clear_cache();zh=self.vae.encode(ht);self.vae.clear_cache();zg=self.vae.encode(gt)
            gen=torch.Generator(device=self.device).manual_seed(seed+99);x=torch.randn((1,12,4),generator=gen,device=self.device)
            x[:,:4]=zh;x[:,8:]=zg;active=torch.zeros((1,12),device=self.device);active[:,4:8]=1
            for i in range(self.steps):
                x+=active[...,None]*self._velocity(x,active*(1-i/self.steps),text)/self.steps
            self.vae.clear_cache();raw_dec=self.vae.decode(x);mid_fd=raw_dec[:,13:29].float()
            if self.bridge_head is not None:
                mid_np=self.bridge_head(ht,mid_fd,gt,use_stance_velocity=True,length_mode='history_mean')[0].float().cpu().numpy()
            else:
                mid_np=mid_fd[0].cpu().numpy()
            joined=self.np.concatenate([hf,mid_np,rest_future[:6]])
            placed=self._frames(joined,h,'FD_settle')
            return placed[13:]
