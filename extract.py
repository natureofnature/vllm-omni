from pathlib import Path
import json, pyarrow.parquet as pq
p=Path("/root/.cache/huggingface/hub/datasets--Hothan--Omni-DuplexEval/snapshots/de63329f76daa5e0c604363ef6a2c383dfba45f6/data")
dest=Path('/bench/clip')
dest.mkdir(exist_ok=True)
for path in sorted(p.glob("PR_correction-*.parquet")):
    src=pq.ParquetFile(path)
    print(path.name,src.schema_arrow.names)
    ids=src.read(columns=["id"]).to_pydict()["id"]
    print(str(ids[:6]))
    if "3" not in list(map(str,ids)):continue
    for batch in src.iter_batches(batch_size=1):
        row=batch.to_pylist()[0]
        if str(row["id"])!="3":continue
        for k,v in list(row.items()):
            if isinstance(v,dict) and v.get("bytes") is not None:
                blob=v["bytes"]
                name=dest/(k+(".mp4" if "video" in k else ".wav"))
                name.write_bytes(blob)
                row[k]=str(name)
                print(k,len(blob))
            elif isinstance(v,bytes):
                name=dest/(k+(".mp4" if "video" in k else ".wav"))
                name.write_bytes(v)
                row[k]=str(name)
                print(k,len(v))
        row['split']='PR_correction'
        (dest/"one.jsonl").write_text(json.dumps(row,ensure_ascii=False)+"\n")
        print('done')
        quit()
raise ValueError("missing")
