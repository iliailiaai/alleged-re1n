"""Сверить частичные outputs с checkpoint и обновить проверяемый resume-манифест."""
import fcntl,gzip,hashlib,json,os,shutil,time
from pathlib import Path
assert (os.getuid(),os.getgid())==(1003,1004)
root=Path('/home/st107742/arpt/data/synth-resume-gpu4567-20261025/wanjuan-continuation')
path=root/'manifest.json';original=path.read_bytes();m=json.loads(original);assert m['resume_marker']==28122
cp=Path(m['checkpoint']);out=Path(m['output'])
lock=(cp/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
marker=int((cp/'last_chunk/00000.txt').read_text());assert marker==32744
outputs={int(p.name.split('chunk_')[1].split('.')[0]):p for p in out.glob('00000_chunk_*.jsonl.gz')}
assert set(range(marker+1)) <= set(outputs)
with gzip.open(outputs[marker],'rt') as h:assert sum(1 for line in h if line.strip())==1000
seeds={};fingerprints=[];all_ids=set();stats=[];pending=[]
for p in sorted((cp/'00000').glob('chunk_*.jsonl')):
 index=int(p.stem.split('_')[1]);assert index>marker
 rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
 assert 0<len(rows)<=1000
 byid={r['id']:r for r in rows};assert len(byid)==len(rows) and not all_ids.intersection(byid);all_ids.update(byid)
 for r in rows:
  h=hashlib.sha256(r['metadata']['input']['text'].encode()).hexdigest()
  assert h==r['metadata']['source_text_sha256'];fingerprints.append([r['id'],h])
 seeds[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 op=outputs.get(index);n=0;partial=False
 if op:
  try:
   with gzip.open(op,'rt') as handle:
    for line in handle:
     try:r=json.loads(line)
     except json.JSONDecodeError:partial=True;break
     assert r['id'] in byid and all(byid[r['id']][k]==v for k,v in r.items()),(index,r['id'])
     n+=1
  except (EOFError,OSError):partial=True
  pending.append(op)
 stats.append(dict(chunk=index,checkpoint_rows=len(rows),verified_output_rows=n,partial_gzip=partial))
assert {p for i,p in outputs.items() if i>marker}==set(pending)
assert len(all_ids)==sum(x['checkpoint_rows'] for x in stats)==8528
backup=root/'resume-20261026-dp4-backup';backup.mkdir(exist_ok=False)
(backup/'manifest.json').write_bytes(original);shutil.copy2(cp/'last_chunk/00000.txt',backup/'last_chunk.txt')
shutil.copytree(cp/'00000',backup/'checkpoint_chunks')
(backup/'partial_outputs').mkdir()
for p in pending:shutil.move(str(p),str(backup/'partial_outputs'/p.name))
assert path.read_bytes()==original
m['resume_marker']=marker;m['seed_sha256']=seeds;m['seed_fingerprints']=fingerprints
m['repeat_resume_check']=dict(time=time.time(),backup=str(backup),marker=marker,pending_saved=len(all_ids),checkpoint_counts={f"chunk_{r['chunk']}.jsonl":r['checkpoint_rows'] for r in stats},output_audit=stats,uid=os.getuid())
tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
assert int((cp/'last_chunk/00000.txt').read_text())==marker
assert not any(i>marker for i in [int(p.name.split('chunk_')[1].split('.')[0]) for p in out.glob('00000_chunk_*.jsonl.gz')])
assert all(hashlib.sha256((cp/'00000'/name).read_bytes()).hexdigest()==h for name,h in seeds.items())
(backup/'audit.json').write_text(json.dumps(m['repeat_resume_check'],ensure_ascii=False,indent=2)+'\n')
print(json.dumps(m['repeat_resume_check'],ensure_ascii=False))
