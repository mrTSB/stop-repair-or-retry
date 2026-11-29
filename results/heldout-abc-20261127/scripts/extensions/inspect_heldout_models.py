import json,pickle,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/controller-semantic-hillclimb/followup/round2'))
import continuous_completion_pomdp,bayesian_model_hybrid
base=Path(sys.argv[1]);models={k:pickle.loads((base/'frozen'/f'{k}.pkl').read_bytes()) for k in ('A','C')}
def leaves(model):
    found=[];seen=set()
    def walk(x,path):
        if id(x) in seen:return
        seen.add(id(x))
        if hasattr(x,'directory'):found.append((path,x));return
        for attr in ('classifier','base','mentor','regular','math','science'):
            child=getattr(x,attr,None)
            if child is not None:walk(child,path+'.'+attr)
        for attr in ('models','components'):
            children=getattr(x,attr,None)
            if isinstance(children,dict):
                for k,v in children.items():walk(v,path+'.'+attr+'.'+str(k))
            elif isinstance(children,(list,tuple)):
                for k,v in enumerate(children):walk(v,path+'.'+attr+'.'+str(k))
    walk(model,'model');return found
record={}
for family,model in models.items():
    record[family]=[{'slot':path,'class':type(o).__module__+'.'+type(o).__name__,'directory':o.directory,'temperature':o.temperature} for path,o in leaves(model)]
(base/'model-observers.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
