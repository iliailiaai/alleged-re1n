"""Подготовить неповторяющийся английский train/val из локального FineWeb-Edu."""
import gzip, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer import get_tokenizer
from training.validation_snapshot import sha256_file

assert (os.getuid(),os.getgid()) == (1003,1004)
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
assert not (root/'manifest.json').exists()
source=Path('/mnt/storage/arpt/qwen35-stock-ar40-en55-20260923/new-english/part-00000')
donor_path=Path('/home/st107742/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17/tokenizer.json')
donor=Tokenizer.from_file(str(donor_path));target=get_tokenizer('pretrained');bos=target.get_bos_token_id()
meta=np.load(source/'meta.npy',mmap_mode='r');stock=np.memmap(source/'stock.u32',dtype='<u4',mode='r')
shapes={'train':(190*16,32769),'val':(32,32769)}
arrays={k:np.lib.format.open_memmap(root/(k+'.npy'),mode='w+',dtype='<u4',shape=v).reshape(-1) for k,v in shapes.items()}
positions={k:0 for k in shapes};counts={k:0 for k in shapes};seen=set();started=time.time();processed=0
with gzip.open(source/'provenance.jsonl.gz','rt') as provenance, gzip.open(root/'selected-documents.jsonl.gz','wt') as selected:
 while min(positions[k]/len(arrays[k]) for k in shapes)<1:
  texts=[];records=[]
  for _ in range(128):
   line=next(provenance);row=json.loads(line);index=processed;processed+=1
   m=meta[index];offset=int(m['stock_offset']);length=int(m['stock_length'])
   tokens=stock[offset:offset+length].tolist();assert tokens[-1]==248044
   text=donor.decode(tokens[:-1],skip_special_tokens=False)
   digest=hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
   assert digest==row['sha256'] and len(text.encode())==int(m['bytes'])==row['bytes'],index
   assert int(m['source'])==8 and int(m['val'])==0
   assert digest not in seen,('duplicate',index);seen.add(digest)
   split='val' if int(digest[:16],16)%100<2 else 'train'
   if positions[split]>=len(arrays[split]):continue
   texts.append(text);records.append((row,index,split))
  encoded=target.encode(texts,prepend=bos,num_threads=8) if texts else []
  for ids,(row,index,split) in zip(encoded,records):
   count=min(len(ids),len(arrays[split])-positions[split])
   if count<=0:continue
   arrays[split][positions[split]:positions[split]+count]=ids[:count];positions[split]+=count;counts[split]+=1
   selected.write(json.dumps(dict(split=split,index=index,id=row['id'],sha256=row['sha256'],tokens_used=count,document_tokens=len(ids)))+'\n')
  if processed%4096==0:print('PREP_PROGRESS',processed,positions,round(time.time()-started,1),flush=True)
for a in arrays.values():a.flush()
manifest=dict(source=str(source),source_complete=json.loads((source/'complete.json').read_text()),
 source_tokens_sha256=sha256_file(source/'stock.u32'),donor_tokenizer=str(donor_path),donor_tokenizer_sha256=sha256_file(donor_path),
 tokenizer_from='pretrained',vocab_size=target.get_vocab_size(),bos=bos,processed_documents=processed,selected_documents=counts,
 all_decoded_documents_verified_against_source_sha256=True,duplicate_documents=0,train_val_split='normalized SHA256 prefix16 modulo100 <2 => val; others train',
 train_val_overlap_documents=0,train_target_tokens=190*524288,val_target_tokens=32*32768,
 files={k:dict(file=k+'.npy',shape=shapes[k],sha256=sha256_file(root/(k+'.npy'))) for k in shapes},
 selected_documents_sha256=sha256_file(root/'selected-documents.jsonl.gz'),seconds=time.time()-started,uid=os.getuid())
assert manifest['source_tokens_sha256']==manifest['source_complete']['tokens_sha256']
(root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print('PREP_COMPLETE',json.dumps(manifest,ensure_ascii=False),flush=True)
