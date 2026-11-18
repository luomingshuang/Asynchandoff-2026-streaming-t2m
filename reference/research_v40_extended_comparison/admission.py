"""Portable exclusive-GPU check; no lab manager, preemption or process control."""
from contextlib import contextmanager
from pathlib import Path
import os,subprocess,json,time

@contextmanager
def yieldable_gpu(run,gpus=(0,)):
    if os.environ.get("ASYNCHANDOFF_ALLOW_UNMONITORED_GPU")!="1":
        rows=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader,nounits"],text=True).strip()
        devices=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True).splitlines()
        mapping={int(line.split(",")[0]):line.split(",")[1].strip()for line in devices}
        chosen=next((i for i in gpus if i in mapping and not any(mapping[i] in row for row in rows.splitlines())),None)
        if chosen is None:raise RuntimeError("No idle requested GPU; no other process was changed")
    else:chosen=tuple(gpus)[0];mapping={chosen:"unmonitored"}
    os.environ["CUDA_VISIBLE_DEVICES"]=str(chosen)
    Path(run).mkdir(parents=True,exist_ok=True)
    yield {"physical_GPU":chosen,"UUID":mapping[chosen],"portable_resource_check":True,"original_lab_isolation_reproduced":False}

class IsolationMonitor:
    """Sample competing compute while the context is active; never stop other jobs."""
    def __init__(self, uuid, out, *args):
        self.uuid=uuid; self.out=Path(out); self.samples=[]
    def __enter__(self):
        import threading
        self.start=time.monotonic(); self.stop=threading.Event()
        def poll():
            while not self.stop.is_set():
                try:
                    rows=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader,nounits"],text=True).splitlines()
                    other=[row for row in rows if self.uuid in row and int(row.split(",")[0])!=os.getpid()]
                    self.samples.append(dict(at_s=time.monotonic()-self.start,competing=other))
                except Exception as error:
                    self.samples.append(dict(error=type(error).__name__))
                self.stop.wait(.5)
        self.thread=threading.Thread(target=poll,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join(timeout=5)
        monitored=self.uuid!="unmonitored" and bool(self.samples) and not any("error"in s for s in self.samples)
        report=dict(any_competing_compute=any(s.get("competing")for s in self.samples)if monitored else None,portable_resource_check=True,original_lab_scheduler_reproduced=False,monitoring_complete=monitored,samples=self.samples,elapsed_s=time.monotonic()-self.start)
        self.out.mkdir(parents=True,exist_ok=True)
        (self.out/"isolation_monitor.json").write_text(json.dumps(report,indent=2))
