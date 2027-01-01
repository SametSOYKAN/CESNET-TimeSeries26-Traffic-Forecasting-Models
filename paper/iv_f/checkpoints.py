"""Additional checkpoint diagnostic at the reference learning rate only (no joint tuning)."""
from search import *
import torch
torch.set_num_threads(1)
warnings.filterwarnings("ignore",message="enable_nested_tensor.*")
v=pd.read_csv(O/'validation.csv')
r=v[(v.parameter==.001)].pivot(index='model',columns='epoch',values='daily')
assert (r[4]<r[8]).all()
i,t=getmask(True);ids,y,z,a,b,cap=load(996)
log=[]
for m in net:
 for seed in cfg['base_seeds']:
    model=build(net.index(m))
    model.load_state_dict(torch.load(C/f'{m}_0.001_{seed}_4.pt',map_location='cpu',weights_only=True))
    pred=infer(model,z,a,b,cap,i,t)
    log.append([m,seed,*score(pred,y,i,t).mean().tolist()])
a=pd.DataFrame(log,columns=['model','seed','daily','weekly'])
a.to_csv(O/'checkpoint4_seeds.csv',index=False)
t=a.groupby('model')[['daily','weekly']].mean()
u=pd.read_csv(O/'test.csv');u=u[u.parameter==.001].set_index('model')[['daily','weekly']]
o=t.join(u,lsuffix='_4',rsuffix='_8');o.to_csv(O/'checkpoints.csv');print(o)
