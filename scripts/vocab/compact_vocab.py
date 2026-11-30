"""Physically reduce a byte-level BPE vocabulary with dependency closure and tied-row remapping."""
import argparse,collections,copy,json,pathlib,shutil,unicodedata
from .common import ROOT,atomic_json,jsonl,read_json,sha256,utcnow


def byte_decoder():
    bs=list(range(ord('!'),ord('~')+1))+list(range(ord('¡'),ord('¬')+1))+list(range(ord('®'),ord('ÿ')+1))
    cs=bs[:];extra=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+extra);extra+=1
    return dict(zip(map(chr,cs),bs))


def dependencies(vocab, merges, added):
    pairs={}
    for merge in merges:
        a,b=merge.split(' ') if isinstance(merge,str) else merge
        if a+b in vocab and a in vocab and b in vocab:pairs.setdefault(a+b,(a,b))
    alphabet=set(byte_decoder());cache={};visiting=set()
    def closure(tok):
        if tok in cache:return cache[tok]
        if tok in visiting:raise ValueError('Cyclic BPE merge dependency')
        if tok in alphabet or tok in added:out=frozenset([tok])
        elif tok in pairs:
            visiting.add(tok)
            a,b=pairs[tok]
            out=frozenset([tok])|closure(a)|closure(b)
            visiting.remove(tok)
        else:raise ValueError('Unreachable vocabulary token')
        cache[tok]=out;return out
    return closure


def choose_tokens(data, target, frequencies):
    vocab=data['model']['vocab'];added={a['content']:a['id'] for a in data['added_tokens']}
    combined={**vocab,**added};close=dependencies(vocab,data['model']['merges'],set(added))
    keep=set(byte_decoder())|set(added)
    if not keep<=set(combined) or len(keep)>target:raise ValueError('Byte/special vocabulary cannot fit')
    dec=byte_decoder()
    def readable(tok):
        try:return bytes(dec[c] for c in tok).decode('utf8')
        except (KeyError,UnicodeError):return ''
    by_id=sorted(vocab,key=vocab.get)
    def add(tok):
        try:required=close(tok)
        except ValueError:return
        if len(keep|required)<=target:keep.update(required)
    # Domain frequencies are derived exclusively from train captions and the fixed system template.
    for tok in sorted(frequencies,key=lambda t:(-frequencies[t],combined.get(t,10**9))):
        if tok in combined:add(tok)
    for tok in by_id[:4096]:add(tok)
    han_single=[t for t in by_id if len(readable(t))==1 and '\u3400'<=readable(t)<='\u9fff']
    for tok in han_single[:6000]:add(tok)
    for tok in by_id:
        text=readable(tok)
        if 2<=len(text)<=6 and all('\u3400'<=c<='\u9fff' for c in text):add(tok)
        if len(keep)==target:break
    for tok in by_id:
        add(tok)
        if len(keep)==target:break
    if len(keep)!=target:raise ValueError(f'Could only construct {len(keep)} reachable tokens')
    ordered=sorted(keep,key=combined.get)
    return ordered,{combined[t]:i for i,t in enumerate(ordered)}


def remap_config(value,mapping):
    if isinstance(value,dict):
        out={}
        for k,v in value.items():
            if k.endswith('_token_id') and isinstance(v,int):out[k]=mapping[v]
            elif k.endswith('_token_id') and isinstance(v,list):out[k]=[mapping[x] for x in v]
            else:out[k]=remap_config(v,mapping)
        return out
    if isinstance(value,list):return [remap_config(x,mapping) for x in value]
    return value


def main():
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer,AutoProcessor,AutoConfig
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--size',type=int,default=57344);p.add_argument('--labels',required=True);a=p.parse_args()
    source=pathlib.Path(a.source).resolve();out=pathlib.Path(a.out).resolve()
    if out.exists():raise ValueError('Output already exists; keep immutable compact checkpoints')
    labels=jsonl(a.labels);train={r['id']:r for r in jsonl(ROOT/'experiment_lab/data/train.jsonl')}
    if any(r.get('split')!='train' or r['id'] not in train or r['image_sha256']!=train[r['id']]['image_sha256'] for r in labels):
        raise ValueError('Vocabulary statistics must use frozen training labels only')
    original=AutoTokenizer.from_pretrained(source,local_files_only=True)
    texts=[r['caption'] for r in labels]+[(ROOT/'experiment_lab/prompts/infer_system_prompt.txt').read_text(),'描述图片内容。']
    frequencies=collections.Counter(t for text in texts for t in original.convert_ids_to_tokens(original.encode(text,add_special_tokens=False)))
    data=read_json(source/'tokenizer.json')
    # Some Qwen control tokens exist only in tokenizer_config.json; HF adds them at load.
    configured=read_json(source/'tokenizer_config.json').get('added_tokens_decoder',{})
    present={x['id']:x['content'] for x in data['added_tokens']}
    for token_id, value in configured.items():
        token_id=int(token_id)
        if token_id in present and present[token_id]!=value['content']:
            raise ValueError('Inconsistent source added-token mapping')
        if token_id not in present:data['added_tokens'].append({'id':token_id,**{k:v for k,v in value.items() if k!='__type'}})
    ordered,mapping=choose_tokens(data,a.size,frequencies)
    selected=set(ordered);new=copy.deepcopy(data)
    new['model']['vocab']={t:mapping[i] for t,i in data['model']['vocab'].items() if t in selected}
    new['model']['merges']=[]
    for merge in data['model']['merges']:
        left,right=merge.split(' ') if isinstance(merge,str) else merge
        if left in selected and right in selected and left+right in selected:new['model']['merges'].append(merge)
    for token in new['added_tokens']:token['id']=mapping[token['id']]
    backend=Tokenizer.from_str(json.dumps(new,ensure_ascii=False))
    out.mkdir(parents=True)
    for f in source.iterdir():
        if f.is_file() and (f.suffix in ('.json','.jinja') or f.name=='LICENSE') and f.name not in ('tokenizer.json','vocab.json','model.safetensors.index.json'):
            shutil.copy2(f,out/f.name)
    (out/'tokenizer.json').write_text(json.dumps(new,ensure_ascii=False))
    (out/'vocab.json').write_text(json.dumps(new['model']['vocab'],ensure_ascii=False))
    (out/'merges.txt').write_text('#version: 0.2\n'+'\n'.join(m if isinstance(m,str) else ' '.join(m) for m in new['model']['merges'])+'\n')
    tc=read_json(out/'tokenizer_config.json')
    tc['added_tokens_decoder']={str(mapping[int(k)]):v for k,v in tc.get('added_tokens_decoder',{}).items()}
    atomic_json(out/'tokenizer_config.json',remap_config(tc,mapping))
    cfg=remap_config(read_json(source/'config.json'),mapping)
    cfg['text_config']['vocab_size']=a.size
    atomic_json(out/'config.json',cfg)
    if (out/'generation_config.json').exists():atomic_json(out/'generation_config.json',remap_config(read_json(out/'generation_config.json'),mapping))
    compact=AutoTokenizer.from_pretrained(out,local_files_only=True)
    if len(compact)!=a.size:raise ValueError('Tokenizer size mismatch')
    checks=texts+['中文数字123，红米K80、MacBook、iPhone。','甲\n\n乙\t C','emoji🙂🚀é e\u0301','𠀀繁體中文 عربى हिन्दी']
    for text in checks:
        before=original.decode(original.encode(text,add_special_tokens=False),skip_special_tokens=False)
        after=compact.decode(compact.encode(text,add_special_tokens=False),skip_special_tokens=False)
        if before!=after:raise ValueError('Unicode round-trip mismatch: '+repr(text))
    for token in data['added_tokens']:
        if compact.convert_tokens_to_ids(token['content'])!=mapping[token['id']]:raise ValueError('Control token ID mismatch')
    AutoConfig.from_pretrained(out,local_files_only=True)
    AutoProcessor.from_pretrained(out,local_files_only=True)
    old_ids=torch.tensor(sorted(mapping,key=mapping.get),dtype=torch.long)
    old_size=read_json(source/'config.json')['text_config']['vocab_size']
    state={};sliced=[]
    for f in sorted(source.glob('*.safetensors')):
        with safe_open(f,framework='pt',device='cpu') as sf:
            for key in sf.keys():
                if key in state:raise ValueError('Duplicate checkpoint tensor')
                tensor=sf.get_tensor(key)
                if tensor.ndim==2 and tensor.shape[0]==old_size and (key.endswith('embed_tokens.weight') or key.endswith('lm_head.weight')):
                    tensor=tensor.index_select(0,old_ids);sliced.append(key)
                state[key]=tensor.contiguous()
    if 'model.language_model.embed_tokens.weight' not in sliced:raise ValueError('Input embedding not physically sliced')
    save_file(state,out/'model.safetensors',metadata={'format':'pt'})
    counts=[(len(original.encode(t,add_special_tokens=False)),len(compact.encode(t,add_special_tokens=False))) for t in texts[:len(labels)]]
    atomic_json(out/'vocab_mapping.json',{'new_to_old':old_ids.tolist(),'source_vocab_size':old_size,'target_vocab_size':a.size})
    atomic_json(out/'compact_metadata.json',{'created_at':utcnow(),'source':str(source),'source_tokenizer_sha256':sha256(source/'tokenizer.json'),
        'source_config_sha256':sha256(source/'config.json'),'labels_sha256':sha256(a.labels),'statistics_split':'train','training_caption_count':len(labels),
        'vocab_size':a.size,'sliced_tensors':sliced,'weights_sha256':sha256(out/'model.safetensors'),'pretokenizer_unchanged':True,
        'tokenizer_structure_sha256':sha256(out/'tokenizer.json'),'unicode_checks':len(checks),'control_tokens_checked':len(data['added_tokens']),
        'train_token_ratio':sum(b for _,b in counts)/sum(a for a,_ in counts),'train_token_counts':counts,'recovery_training_done':False})
    print(json.dumps(read_json(out/'compact_metadata.json'),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
