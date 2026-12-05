import os,sys,json,time,subprocess,hashlib,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT.parent/'.cache/huggingface'))
from huggingface_hub import HfApi
OUT=Path(os.environ.get('EFFORTGRAPH_BERT_RUN_DIR',ROOT/'runs/router/bert_family613_v1'));OUT.mkdir(parents=True,exist_ok=True)
f=(OUT/'runner.lock').open('w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
models={'bert_base':'google-bert/bert-base-uncased','roberta_base':'FacebookAI/roberta-base','distilbert_base':'distilbert/distilbert-base-uncased'}
protocol=OUT/'protocol.json'
if not protocol.exists():
 config={'models':{k:{'model':v,'revision':HfApi().model_info(v).sha} for k,v in models.items()},'training':'same graph/self models and inner-selection settings as Qwen comparison','seeds':[0,1,2,3,4],'train':613,'test':96,'new200_test_used':False,'report':'all models; seed1 and five-seed mean; no seed re-selection','pooling':'attention-masked last-layer mean, including special tokens, then L2 normalization','max_tokens':256,'frozen_encoder':True,'embedding_dim':768,'projection':'concatenated question/task1536 ->32; graph/self same projection','input_text':'same as MiniLM/Qwen; no extra instruction','normalization':'training-only; identical existing experiment scheme','selection':'inner3 task-stratified folds x seeds0,1; epochs12,48,144; earliest epoch on ties','runner_sha256':hashlib.sha256((ROOT/'router/bert_family613.py').read_bytes()).hexdigest()}
 write(protocol,config)
config=json.loads(protocol.read_text());completed=[]
for key,spec in config['models'].items():
 p=OUT/key;p.mkdir(exist_ok=True)
 if not (p/'protocol.json').exists():write(p/'protocol.json',{**config,**spec})
 if not (p/'summary.json').exists():
  write(OUT/'status.json',{'stage':'running','current':key,'completed':completed,'pid':os.getpid()})
  with (p/'run.log').open('a') as log:
   r=subprocess.run([sys.executable,str(ROOT/'router/bert_family613.py'),key],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:write(OUT/'status.json',{'stage':'failed','current':key,'exit_code':r.returncode,'completed':completed});sys.exit(r.returncode)
 completed.append(key);print('COMPLETE',key,json.loads((p/'summary.json').read_text())['comparisons'][key],flush=True)
write(OUT/'comparison.json',{k:json.loads((OUT/k/'summary.json').read_text()) for k in config['models']})
write(OUT/'status.json',{'stage':'complete','completed':completed})
