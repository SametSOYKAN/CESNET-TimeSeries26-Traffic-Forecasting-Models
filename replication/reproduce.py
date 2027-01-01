"""CESNET-TimeSeries26. Recompute reported contrasts from recorded forecasts on CPU.
Run with ordinary Python, not python -O. No model is fitted and no network is required.
"""
import json
import hashlib
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, spearmanr
from mask import selftest

ROOT = Path(__file__).resolve().parent
D = ROOT / 'data'
OUT = ROOT / 'results'
N = 'Naive_7@ortak'
R = 'Ridge@1_day'
KEYS = ['kurum_id', 'tau_utc']
TARGETS = ('GUN','HAFTA')
def check(x, message):
    if not x:
        raise ValueError(message)

def read(key):
    return pd.read_csv(D/(key+'.tsv'),sep='\t',encoding='utf-8-sig',float_precision='round_trip')

def write(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8',float_format='%.15g')

def check_input():
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        hx,rel=line.split('  ',1)
        check(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==hx, 'Checksum mismatch for '+rel)
    selftest()
    cfg=json.loads((D/'protocol.json').read_text(encoding='utf8'))
    for key in ('mask','schedule'):
        check(hashlib.sha256((D/(key+'.tsv')).read_bytes()).hexdigest()==cfg[key+'_sha256'],key)
    for phase in ("07A", "07B"):
        rec=json.loads((D/(phase+"_protocol.json")).read_text(encoding="utf8"))
        check(rec["status"]=="COMPLETE",phase+" completion")
        for key in ("schedule_sha256","mask_sha256"):
            check(rec[key]==cfg[key],phase+" "+key)
    check(rec["local_batch"]==32 and rec["local_epochs"]==40,"Local training protocol")
    schedule=read('schedule')
    check(len(schedule)==137728 and len(schedule.drop_duplicates(['kurum_id','tau_train_day']))==84921,'Draws')
    check(schedule.groupby(['kurum_id','epoch']).size().eq(64).all(),'Sampling')
    check(schedule.groupby('epoch').batch_id.nunique().sum()==2152,'Updates')
    check(schedule.epoch.nunique()==8 and schedule.groupby(["epoch","batch_id"]).size().eq(64).all(),"Global batch size")
    check(schedule.groupby("kurum_id").size().eq(512).all() and 512//rec["local_batch"]*rec["local_epochs"]==640,"Local updates")
    print("Verified 17,216 samples per global epoch, 2,152 global and 640 local updates per fit")
    mask=read('mask')
    check(len(mask)==5248 and mask.kurum_id.nunique()==256 and mask.tau_utc.nunique()==23,'Mask')
    check(pd.to_datetime(mask.tau_utc,utc=True).dt.dayofweek.eq(0).all(),'Monday')
    return mask, cfg['policy']

def metrics(t,cols,target):
    # All days/weeks have equal weight within one institution. Score each run before averaging.
    blocks=[]
    for i,u in t.groupby('kurum_id',sort=True):
        y=u.gercek.to_numpy(float)[:,None]
        f=u[cols].to_numpy(float)
        e=y-f
        a=np.abs(e)
        d=np.abs(y)+np.abs(f)
        den=float(u.payda.iloc[0])
        ss=((y-y.mean())**2).sum()
        block=pd.DataFrame({
            'target':target, 'institution':i, 'run':cols,
            'model':[c.partition('__seed_')[0] for c in cols],
            'mae':a.mean(0), 'under':np.maximum(e,0).mean(0), 'over':np.maximum(-e,0).mean(0),
            'rmse':np.sqrt((e**2).mean(0)),
            'smape':np.divide(200*a,d,out=np.zeros_like(a),where=d>0).mean(0),
            'wape':100*a.sum(0)/np.abs(y).sum() if np.abs(y).sum()>0 else np.nan,
            'mase':a.mean(0)/den if den>0 else np.nan,
            'r2':1-(e**2).sum(0)/ss if ss>0 else np.nan})
        blocks.append(block)
    return pd.concat(blocks,ignore_index=True)

def scores(mask):
    frames=[]
    truth={}
    for group,ncols in [('06B',14),('06C',40),('07A',34),('07B',21)]:
        day,week=read(group+'_daily'),read(group+'_weekly')
        for t,target,key in [(day,'GUN',KEYS+['gun_ufku']),(week,'HAFTA',KEYS)]:
            check(not t.duplicated(key).any(),group+' duplicate keys')
            check(set(t.set_index(KEYS).index)==set(mask.set_index(KEYS).index),'Cohort mismatch')
            now=t.set_index(key).sort_index()
            if target not in truth: truth[target]=now
            for c in ['gercek','payda']+([N] if group=='06C' else []):
                np.testing.assert_allclose(now[c],truth[target][c],rtol=1e-11)
            cols=[c for c in t if c not in key+['gercek','payda'] and not (group=='06C' and c==N)]
            check(len(cols)==ncols and np.isfinite(t[cols]).all().all(),'Invalid predictions')
            frames.append(metrics(t,cols,target))
        check(day.groupby(KEYS).gun_ufku.nunique().eq(7).all(),'Incomplete week')
        xs=['gercek']+cols
        np.testing.assert_allclose(day.groupby(KEYS)[xs].sum(),week.set_index(KEYS).sort_index()[xs],atol=1e-6,rtol=1e-11)
    raw=pd.concat(frames,ignore_index=True)
    check(len(raw)==109*256*2,'Raw scores')
    seedmeans=raw.groupby(['target','model','run']).mae.mean()
    disp=seedmeans.groupby(level=[0,1]).agg(['size','mean','std'])
    disp['cv_pct']=100*disp['std']/disp['mean']
    write(disp.reset_index(),'seed_variation')
    inst=raw.groupby(['target','institution','model']).mean(numeric_only=True)
    check(len(inst)==18944,'Institution scores')
    write(inst.reset_index(),'institution_scores')
    write(inst.groupby(level=[0,2]).count().reset_index(),'defined_counts')
    macro=inst.groupby(level=[0,2]).mean()
    macro['median_mae']=inst.mae.groupby(level=[0,2]).median()
    macro['rank']=macro.mae.groupby(level=0).rank()
    macro['skill_pct']=100*(1-macro.mae/macro.mae.groupby(level=0).transform(lambda x:x.loc[x.name,N]))
    write(macro.sort_values(['target','mae']).reset_index(),'macro')
    return inst.mae.unstack(),macro,truth

def holm(p):
    o=np.argsort(np.asarray(p),kind='stable')
    ordered=np.maximum.accumulate(np.asarray(p)[o]*np.arange(len(o),0,-1)).clip(max=1)
    return ordered[np.argsort(o)]

def bootstrap(matrix):
    # Equivalent to mean(matrix[draws],axis=1), using multiplicities to bound memory.
    b=np.random.default_rng(47).integers(0,256,size=(10000,256))
    counts=np.stack([np.bincount(x,minlength=256) for x in b]).astype(float)
    return {t:pd.DataFrame((counts@matrix.loc[t].to_numpy())/256,columns=matrix.columns) for t in TARGETS}

def inference(m,bs):
    for fam,n in [('family378',378),('family42',84),('family14',28)]:
        plan=read(fam)
        check(len(plan)==n,'Comparison family size')
        records=[]
        for row in plan.itertuples():
            t,a,b=row.hedef,row.ref,row.cmp
            d=m.loc[t,b]-m.loc[t,a]
            diff=bs[t][b]-bs[t][a]
            low,hi=np.quantile(diff,[.025,.975])
            p=wilcoxon(d,zero_method='wilcox',alternative='two-sided').pvalue
            np.testing.assert_allclose([d.mean(),p],[row.ort_fark,row.p_wilcoxon],rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose([low,hi],[row.CI95_alt,row.CI95_ust],atol=1e-5,rtol=1e-9)
            records.append(dict(target=t,ref=a,cmp=b,mean_gap=d.mean(),median_gap=d.median(),
                                ci_low=low,ci_high=hi,wins=int((d<0).sum()),p=p))
        df=pd.DataFrame(records)
        if n==378:
            df['p_adjusted']=holm(df.p)
            sub=df.assign(pair=[(r.target,*sorted((r.ref,r.cmp))) for r in df.itertuples()]).drop_duplicates('pair').copy()
            sub['p_unique']=holm(sub.p)
            check(len(sub)==358 and (df.p_adjusted<.05).sum()==272,'Primary tests')
            check(((sub.p_adjusted<.05)!=(sub.p_unique<.05)).sum()==1,'Unique tests')
            write(sub.drop(columns=['pair']),'unique358')
        else:
            df['p_adjusted']=df.groupby('target').p.transform(holm)
        np.testing.assert_allclose(df.p_adjusted,plan.p_holm_tumu if n==378 else plan.p_holm_hedef,atol=1e-12)
        write(df,fam)
        print('Verified',n,'two-sided paired comparisons for',fam)

def figures(m,bs):
    scale=['10_minutes','1_hour','1_day']
    base=['Ridge','HGB','SARIMA','LSTM_MIMO7','GRU_MIMO7','DLinear_MIMO7','PatchTST_MIMO7']
    pairs=read('family14').query("hedef=='GUN'").iloc[[8,0,1,2,3,4,5,6,7]]
    strategies=[]
    for model in ['Ridge','HGB']:
        for prefix,suffix in [('','47A'),('Global_','47Y')]:
            strategies.extend(prefix+model+'_'+mode+'@1_day_'+suffix for mode in ['Direct7','Recursive1'])
    strategies.extend(model+'_'+mode+'@1_day' for model in ['LSTM','GRU'] for mode in ['MIMO7','Recursive1'])
    rows=[]
    def add(fig,i,j,t,name,b,est):
        lo,hi=np.quantile(b,[.025,.975])
        rows.append(dict(figure=fig,category=i,series=j,target=t,model=name,estimate=est,low=lo,high=hi))
    for j,t in enumerate(TARGETS):
        avg=m.loc[t].mean()
        b=bs[t]
        for i,model in enumerate(base):
            for k,u in enumerate(scale):
                nm=model+'@'+u
                add(j+1,i,k,t,nm,b[nm]/1000,avg[nm]/1000)
        for i,nm in enumerate(strategies):
            add(3,i,j,t,nm,100*(1-b[nm]/b[N]),100*(1-avg[nm]/avg[N]))
        for i,(a,c) in enumerate(zip(pairs.ref,pairs.cmp)):
            add(4,i,j,t,c,100*(b[c]/b[a]-1),100*(avg[c]/avg[a]-1))
    x=pd.DataFrame(rows)
    write(x,'figure_intervals')
    print(x.groupby('figure').agg({'low':'min','high':'max'}))

def periods(m,policy):
    z=read('periods').drop_duplicates(['hedef','kurum_id','yapilandirma'])
    check(len(z)==252*22*2,'Period alignment')
    orders=[]
    for t in TARGETS:
        p=z[z.hedef==t]
        va=p.pivot(index='kurum_id',columns='yapilandirma',values='val_MAE')
        te=p.pivot(index='kurum_id',columns='yapilandirma',values='test_MAE')
        np.testing.assert_allclose(te,m.loc[t].loc[te.index,te.columns],rtol=1e-11)
        a,b=va.mean(),te.mean()
        y=pd.DataFrame({'model':va.columns,'target':t,'validation':a,'test':b,'change_pct':100*(b/a-1),'validation_skill':100*(1-a/a[N]),'test_skill':100*(1-b/b[N])})
        write(y,'period_'+t)
        seen=set()
        for group in ['main_panel','daily_control_panel']:
            names=policy[group]
            q=m.loc[t,names]
            ranks=q.rank(axis=1)
            fr=friedmanchisquare(*[q[x] for x in names]).statistic
            im=(255*fr)/(256*(len(names)-1)-fr)
            rho=spearmanr(a[names],b[names]).statistic
            print(t,group,'Friedman, Iman-Davenport, Spearman',fr,im,rho)
            write(pd.DataFrame({'model':names,'mean_rank':ranks.mean(),'wins':(ranks==1).sum()}),'ranks_'+group+'_'+t)
            for i,j in itertools.combinations(sorted(names),2):
                if (i,j) in seen:continue
                seen.add((i,j))
                orders.append((t,i,j,(a[i]-a[j])*(b[i]-b[j])<0))
        print(t,'Ridge/Naive-7 period reversals',int(((va[R]-va[N])*(te[R]-te[N])<0).sum()))
    check(len(orders)==358 and sum(x[-1] for x in orders)==78,'Reversals')
    write(pd.DataFrame(orders,columns=['target','a','b','reversal']),'period_pairs')

def scenario(m,macro,truth):
    # Descriptive only. Weights represent hypothetical relative costs.
    cost=[]
    for t in TARGETS:
        for name in [R,N]:
            y=macro.loc[(t,name)]
            for u,o in [(1,1),(2,1),(1,2)]:
                cost.append((t,name,u,o,y.under,y.over,u*y.under+o*y.over))
    write(pd.DataFrame(cost,columns=['target','model','under_weight','over_weight','under','over','loss']),'asymmetric')
    ratios=100*(1-macro.loc['HAFTA'].mae/(7*macro.loc['GUN'].mae))
    write(ratios.rename('cancelled_pct').reset_index(),'cancellation')
    flips=sum((macro.loc['GUN'].mae[i]-macro.loc['GUN'].mae[j])*(macro.loc['HAFTA'].mae[i]-macro.loc['HAFTA'].mae[j])<0 for i,j in itertools.combinations(m.columns,2))
    check(flips==91,'Target reversals')
    short=truth['GUN']
    a=short[R]-short.gercek
    b=short[N]-short.gercek
    g=[0,1]
    check(((a.abs().groupby(level=g).mean()-b.abs().groupby(level=g).mean())*(a.groupby(level=g).sum().abs()-b.groupby(level=g).sum().abs())<0).sum()==1213,'Case flips')
    x=short.loc[26]
    f=x['HGB@1_day']
    abs_err=(f-x.gercek).abs()
    write(pd.DataFrame([{'group':label,'days':int(idx.sum()),'days_pct':100*idx.mean(),'error_pct':100*abs_err[idx].sum()/abs_err.sum()} for label,idx in [('under',f<x.gercek),('over_below_peak',(f>=x.gercek)&(f<=x.gercek.max())),('over_above_peak',f>x.gercek.max())]]),'case26')

def verify_cohorts(mask,policy):
    val=read('validation_mask')
    check(len(val)==1484 and val.kurum_id.nunique()==255 and val.tau_utc.nunique()==8 and val.ortak_maske.all(), 'Validation panel')
    check(val.groupby('kurum_id').size().eq(8).sum()==98,'Balanced validation panel')
    check(len(set(val.kurum_id)&set(mask.kurum_id))==252,'Cross-period panel')
    c=read('candidates')
    check(len(c)==9953 and not c.duplicated(KEYS).any(),'Candidate duplicates or omissions')
    check(set(c.kurum_id)==set(policy['candidate_ids']) and c.tau_utc.nunique()==37, 'Candidate grid')
    seasons=['10_minutes','1_hour','1_day']
    cover=c[['coverage631_'+x for x in seasons]].ge(.85).all(axis=1)
    lag=c[['lag_complete_'+x for x in seasons]].all(axis=1)
    check(cover.equals(c.sarima_coverage_ok) and lag.equals(c.sarima_lag_ok),'Coverage or seasonal lag')
    reason=np.select([~c.history_complete,~c.target_complete,~c.history_agree,~c.target_agree,~cover,~lag],
                     ['HISTORY_INCOMPLETE','TARGET_INCOMPLETE','HISTORY_AGGREGATE_MISMATCH','TARGET_AGGREGATE_MISMATCH','SARIMA_TRAILING_COVERAGE','SARIMA_SEASONAL_LAG'],
                     default='ELIGIBLE')
    check((reason==c.primary_reason).all() and ((reason=='ELIGIBLE')==c.ortak_maske).all(),'Exclusion rules')
    pd.testing.assert_frame_equal(mask,c.loc[reason=='ELIGIBLE',mask.columns].reset_index(drop=True))
    write(c.groupby('primary_reason').size().reset_index(name='institution_weeks'),'eligibility')
    print('Verified 9,953 historical candidates, 1,484 validation institution-weeks and 252 common institutions')

def diagnostics(m,macro,truth,policy):
    # Compare the primary panel to archived summaries after recomputing all input scores.
    base=read('main_macro').set_index(['hedef','yapilandirma'])
    for old,new in [('makro_MAE','mae'),('makro_RMSE','rmse'),('makro_SMAPE_yuzde','smape'),('makro_WAPE_yuzde','wape'),('makro_MASE','mase'),('makro_R2','r2'),('medyan_MAE','median_mae')]:
        np.testing.assert_allclose(macro.loc[base.index.to_list(),new],base[old],rtol=1e-8,atol=1e-8)
    train=read('train_gap').set_index('yapilandirma')
    current=macro.loc['GUN'].loc[train.index,'mae']
    ratios=current/train.train_makro_MAE
    np.testing.assert_allclose(current,train.test_makro_MAE,rtol=1e-10)
    np.testing.assert_allclose(ratios,train.makro_test_bolu_train,rtol=1e-10)
    write(pd.DataFrame({'model':train.index,'train_mae':train.train_makro_MAE,'test_mae':current,'ratio':ratios}),'training_ratios')
    local=read('local_cost')
    other=read('other_cost')
    rnn=read('rnn_cost')
    checks=[]
    for a in ('LSTM','GRU','DLinear','PatchTST'):
        name=a+'_MIMO7'
        subset=local[local.yapilandirma=='Local_'+name+'@1_day_47Y']
        if a in ('LSTM','GRU'):
            g=rnn[(rnn.olcek=='1_day')&(rnn.model==name)]
            sec,peak,pars=g.train_seconds.mean(),g.gpu_peak_alloc_MiB.mean(),g.parameters.mean()
        else:
            g=other[other.yapilandirma==name+'@1_day']
            sec,peak,pars=g.egitim_sn.mean(),g.gpu_peak_MiB.mean(),g.parametre_veya_yaprak.mean()
        check(len(g)==5 and len(subset)==5 and (subset.parametre_kurum_basi==pars).all(),'Architecture inventory')
        checks.append(dict(network=a,parameters=pars,global_mean_seconds=sec,global_peak_mean_MiB=peak,
                           local_total_seconds=subset.egitim_sn_269kurum.sum(),local_inference_seconds=subset.cikarim_sn.sum()))
    write(pd.DataFrame(checks),'training_cost')
    # Recompute summaries of rank tests and their agreement at each panel size.
    from scipy.stats import studentized_range
    rows=[]
    test=pd.read_csv(OUT/'family378.csv').rename(columns={'target':'hedef','p_adjusted':'p_holm_tumu'})
    test['panel']=read('family378').panel
    for panel,group in test.groupby('panel'):
        names=policy['main_panel'] if panel=='ANA' else policy['daily_control_panel']
        k=len(names)
        cd=studentized_range.ppf(.95,k,np.inf)*np.sqrt(k*(k+1)/(12*256))
        for t,q in group.groupby('hedef'):
            avg=m.loc[t,names].rank(axis=1).mean()
            for row in q.itertuples():
                gap=avg[row.cmp]-avg[row.ref]
                rows.append(dict(panel=panel,target=t,ref=row.ref,cmp=row.cmp,rank_gap=gap,critical_difference=cd,
                                 nemenyi=abs(gap)>cd,wilcoxon_holm=row.p_holm_tumu<.05))
    tests=pd.DataFrame(rows)
    check((tests.nemenyi==tests.wilcoxon_holm).sum()==329,'Rank-test decisions')
    write(tests,'nemenyi')
    def record(label,x,y):
        a=np.sign(x.to_numpy());b=np.sign(y.to_numpy())
        count=[int(((a==s)&(b==t)).sum()) for s,t in [(-1,-1),(-1,1),(1,-1),(1,1)]]
        check(sum(count)==len(x),'Tied scores in transition table')
        return [label,len(x),*count,100*(count[1]+count[2])/len(x)]
    day=truth['GUN']
    err1=day[R]-day.gercek;err2=day[N]-day.gercek
    d=err1.abs().groupby(level=[0,1]).mean()-err2.abs().groupby(level=[0,1]).mean()
    w=err1.groupby(level=[0,1]).sum().abs()-err2.groupby(level=[0,1]).sum().abs()
    transitions=[record('target_institution_week',d,w),
                 record('target_institution',m.loc['GUN',R]-m.loc['GUN',N],m.loc['HAFTA',R]-m.loc['HAFTA',N])]
    p=read('periods').drop_duplicates(['hedef','kurum_id','yapilandirma'])
    for t in TARGETS:
        ma=p.loc[p.hedef==t].pivot(index='kurum_id',columns='yapilandirma',values=['val_MAE','test_MAE'])
        transitions.append(record('period_'+t,ma.val_MAE[R]-ma.val_MAE[N],ma.test_MAE[R]-ma.test_MAE[N]))
    write(pd.DataFrame(transitions,columns=['unit','count','R_R','R_N','N_R','N_N','change_pct']),'transitions')
    print('Verified primary scores, training gaps, recorded timings and rank decisions')


def main():
    if not __debug__:raise RuntimeError('Run without -O')
    mask,p=check_input()
    OUT.mkdir(exist_ok=True)
    verify_cohorts(mask,p)
    m,macro,truth=scores(mask)
    bs=bootstrap(m)
    inference(m,bs)
    diagnostics(m,macro,truth,p)
    figures(m,bs)
    periods(m,p)
    scenario(m,macro,truth)
    print('PASS: 37 configurations, 256 institutions, 5,248 institution-weeks. See results/.')
if __name__=='__main__':main()
