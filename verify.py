import hashlib,json,pathlib,wave
def verify(p):
    meta=json.loads((p/"summary.json").read_text())
    assert meta['commit']=='ae3feb0a248ac2f9032fc0b74ecba6654b5be818'
    def sound(name):
        with wave.open(str(p/name)) as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,24000,2)
            return f.readframes(f.getnframes())
    out=sound("assistant.wav")
    inp=sound("input.wav")
    records=[json.loads(s) for s in (p/'events.jsonl').read_text().splitlines()]
    assert not any(r["type"]=="error" for r in records)
    audio=[r for r in records if r["type"]=="response.output_audio.delta"]
    text=[r for r in records if r["type"]=="response.output_audio_transcript.delta"]
    inputs=[r for r in records if r["type"]=="input_audio_buffer.append"]
    assert len({r["response_id"] for r in text+audio})==1 and audio and inputs and text
    assert len(inp)==3840*len(inputs) and all(r["samples"]==1920 for r in inputs)
    offset=0
    for r in audio:
        assert offset==2*r["offset_samples"]
        end=offset+2*r["samples"]
        assert hashlib.sha256(out[offset:end]).hexdigest()==r["sha256"]
        offset=end
    assert offset==len(out)
    caption="".join(r["delta"] for r in text)
    assert caption and caption==(p/"caption.txt").read_text()
    if p.name=="direct":
        assert [r["transcript"] for r in records if r["type"]=="response.output_audio_transcript.done"]==[caption]
        assert [r["status"] for r in records if r["type"]=="response.done"]==["cancelled"]
        assert records[-1]["type"]=="session.closed"
    else:
        shown=" ".join(l for l in (p/"display.txt").read_text().splitlines() if l.strip()!="ASSISTANT")
        assert caption.split()==shown.split()
    closed=[r["ms"] for r in records if r["type"]=="session.closed"]
    end=next(r["ms"] for r in records if r["type"]=="session.close")
    print(p.name, len(inputs),len(audio),sum(bool(r["delta"]) for r in text), closed[0]-end if closed else 'ACK not observed')
if __name__=='__main__':
    for d in sorted(pathlib.Path(__file__).parent.glob("*/events.jsonl")):
        verify(d.parent)
