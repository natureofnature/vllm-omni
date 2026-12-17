import wave
import atexit, json, runpy
from pathlib import Path
from vllm_omni.clients.duplex import EventCollector

sessions = []
init = EventCollector.__init__
def record(self, *args, **kwargs):
    init(self,*args,**kwargs)
    sessions.append(self)
EventCollector.__init__ = record

@atexit.register
def save():
    with open("trace.jsonl", "w") as out:
        for n, c in enumerate(sessions):
            if not c.events:
                continue
            print(json.dumps(dict(session=n, sample_rate=c.output_sample_rate_hz,appends=[r["sent_at_s"] for r in c.client_appends])),file=out)
            with wave.open(f"output-{n}.wav","wb") as w:
                w.setparams((1,2,c.output_sample_rate_hz,0,"NONE","NONE"))
                w.writeframes(c.audio_bytes())
            for e, t in zip(c.events,c.event_received_at_s):
                v = dict(session=n,received=t,type=e.get("type"),response_id=c.response_id(e))
                for k in ["_client_packet_received_at_s","_client_pcm_bytes"]:
                    if k in e:
                        v[k] = e[k]
                if isinstance(e.get("units"),list):
                    v["units"] = [{k:u.get(k) for k in ["decision","end_ms"]} for u in e["units"]]
                if ("text" in e.get("type","") or "transcript" in e.get("type","")) and isinstance(e.get("delta"),str):
                    v["text"]=e["delta"]
                if e.get("type")=="response.done":
                    v["status"]=(e.get("response") or {}).get("status")
                print(json.dumps(v),file=out)
runpy.run_module("vllm_omni.entrypoints.cli.main",run_name="__main__")
