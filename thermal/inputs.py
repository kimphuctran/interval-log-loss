"""Optional source-level checks after data preparation. Reads text, writes counts only."""
import json,csv,hashlib
from pathlib import Path
from statistics import mean
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

local=Path('models/Qwen2.5-0.5B/tokenizer.json')
if not local.is_file():
    local=hf_hub_download('Qwen/Qwen2.5-0.5B',filename='tokenizer.json',
                          revision='060db6499f32faf8b98477b0a26969ef7d8b9987')
tok=Tokenizer.from_file(str(local))
seen=set()
summary=[]
for part,split,n,sha in [
    ('valid','train',48,'17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'),
    ('test','test',120,'3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14')]:
    raw=Path('data/gsm8k_'+split+'.raw').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    texts=[json.loads(line)['question'].strip() for line in raw.splitlines()]
    listing=[json.loads(line) for line in Path('data/gsm8k_'+part+'.jsonl').read_text().splitlines()]
    ids=[]; words=[]; lengths=[]
    for q in listing:
        i=int(q['id'].rsplit('_',1)[1])
        assert q['id']==f'gsm8k_{split}_{i:05d}' and q['text']==texts[i]
        t=tok.encode(q['text'],add_special_tokens=False).ids
        if len(t)<49: continue
        assert tuple(t[:49]) not in seen
        seen.add(tuple(t[:49]))
        ids.append(q['id'])
        lengths.append(len(t)); words.append(len(q['text'].split()))
        if len(ids)==n: break
    with open('thermal/'+part+'.csv') as f:
        assert [r['id'] for r in csv.DictReader(f)]==[name for name in ids for _ in range(32)]
    summary.append(dict(split=split,questions=len(ids),mean_words=mean(words),
                        mean_tokens=mean(lengths),min_tokens=min(lengths),max_tokens=max(lengths)))
assert len(seen)==168
with open('thermal/inputs.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
print('Verified all question IDs, raw SHA-256, text, lengths and distinct 49-token prefixes.')
