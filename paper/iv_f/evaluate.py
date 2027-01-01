"""Score only the previously selected candidate and the fixed CPU reference on the historical test."""
from search import *
def run():
    choose=json.loads((O/'selection.json').read_text())
    v=pd.read_csv(O/'validation.csv')
    assert len(v)==25
    for m in tab+net:
        d=v[(v.model==m)&(v.epoch!=4)].copy()
        assert len(d)==3 and d.loc[d.parameter==choose[m],'daily'].iat[0]==d.daily.min()
    i,t=getmask(True); data=load(996);ids,y,z,a,b,cap=data
    rows=[];errors=[]
    def log(m,p,seed,pred):
        err=score(pred,y,i,t);assert len(err)==256
        rows.append([m,p,seed,*err.mean().tolist()])
        errors.append(err.reset_index().assign(model=m,parameter=p,seed=seed))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m in tab:
            for p in dict.fromkeys([1.,choose[m]]):log(m,p,0,table(m,p,data,i,t,pool))
    import torch
    torch.set_num_threads(1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="enable_nested_tensor.*")
        for m in net:
            for p in dict.fromkeys([.001,choose[m]]):
                for s in cfg['base_seeds']:
                    model=build(net.index(m))
                    model.load_state_dict(torch.load(C/f'{m}_{p}_{s}_8.pt',map_location='cpu',weights_only=True))
                    log(m,p,s,infer(model,z,a,b,cap,i,t))
    pd.concat(errors,ignore_index=True).to_csv(O/'test_per_institution.csv',index=False)
    rr=pd.DataFrame(rows,columns=['model','parameter','seed','daily','weekly'])
    rr.to_csv(O/'test_seeds.csv',index=False)
    g=rr.groupby(['model','parameter'],sort=False)[['daily','weekly']].mean().reset_index()
    g['selected']=g.apply(lambda r:r.parameter==choose[r.model],axis=1)
    g.to_csv(O/'test.csv',index=False)
    print(g.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
