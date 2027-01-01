"""Render the English Supplementary Tables S1-S5 from the archived numerical tables."""
from pathlib import Path
import csv
from decimal import Decimal
import json
import os
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit

HOME = Path(__file__).resolve().parent
DATA = HOME/'supplement'
OUT = HOME/'deliver'
OUT.mkdir(exist_ok=True)
fontdir = Path(os.environ.get('LIBERATION_SANS_DIR','/usr/share/fonts/truetype/liberation/'))
for face,sty in [('R','Regular'),('B','Bold')]:
    pdfmetrics.registerFont(TTFont(face,str(fontdir/f'LiberationSans-{sty}.ttf')))
W,H=612,792
L=32
R=W-L
A=R-L
INK='#132D41'
MUT='#384F60'
TEAL='#026760'
TINT='#E2F2EE'
GREY='#F1F5F8'
LINE='#C0CFD7'
WHITE='#FFFFFF'
name='Input Resolution for Institutional IP Flow Forecasting With Local and Global Models'
C=canvas.Canvas(str(OUT/'CESNET_TNSM_S1_S5_EN.pdf'),pagesize=(W,H),invariant=1,initialFontName="R",initialFontSize=9,pageCompression=1)
C.setAuthor('Samet Soykan and Filiz Ersöz')
C.setTitle('Supplementary Tables S1–S5 | '+name)
C.setSubject('Paired inference, monitoring sensitivity, benchmark scores and validation-based selection')
C.setCreator('CESNET-TimeSeries26 study')
C.showOutline()
sw=pdfmetrics.stringWidth
def load(f):
    with (DATA/f).open(encoding='utf-8-sig',newline='') as fh:
        return list(csv.DictReader(fh,delimiter='\t' if f.endswith('.tsv') else ','))
def write(x,y,t,fs=9,face='R',color=INK,align='left',limit=None):
    t=str(t)
    width=sw(t,face,fs)
    if limit is not None:
        assert width<=limit+.25, (t,fs,width,limit)
    start=x if align=='left' else x-width/2 if align=='center' else x-width
    assert start>L-1 and start+width<R+1,(t,start,width)
    C.setFont(face,fs)
    C.setFillColor(HexColor(color))
    C.drawString(start,H-y,t)
def rect(x,top,w,h,co):
    C.setFillColor(HexColor(co))
    C.rect(x,H-top-h,w,h,fill=1,stroke=0)
def line(y,col=LINE,w=.6):
    rect(L,y,A,w,col)
def para(y,s,fs=9.45,gap=8,co=MUT,leading=None,face='R'):
    for t in simpleSplit(s,face,fs,A-.5):
        write(L,y+fs,t,fs,face,co)
        y+=leading or fs*1.28
    return y+gap
def sec(y,text):
    write(L,y+11.4,text,11.2,'B',TEAL)
    return y+18
def head(page,section,title,label):
    C.bookmarkPage('p'+str(page))
    C.addOutlineEntry(label,'p'+str(page))
    write(L,27,'SUPPLEMENTARY TABLES S1–S5',9.4,'B',TEAL)
    write(R,27,'Samet Soykan and Filiz Ersöz',9.1,'R',MUT,'right')
    write(L,43,name,9.85,'R',INK)
    line(51,INK,1.1)
    write(L,76,section,17.2,'B',TEAL)
    write(L+35,76,title,16.2,'B',INK,limit=A-35)
    line(755,LINE,.85)
    write(L,772,'CESNET-TimeSeries26',8.4,'B',MUT)
    for j,t in enumerate([1,3,4,6,7]):
        x=254+j*26
        write(x,772,'S'+str(j+1),8.6,'B',TEAL if section=='S'+str(j+1) else MUT,'center')
        C.linkRect('', 'p'+str(t), (x-11,14,x+11,31),relative=0,thickness=0)
    write(R,772,f'{page}  /  7',8.55,'B',MUT,'right')
    return 86
def finish(page,y):
    print('Page',page,'bottom',round(y,1),flush=True)
    assert y<=754
    C.showPage()
def fmt(x,n=2,sig=False):
    q=Decimal(str(x))
    if q==0:q=abs(q)
    return format(q, ('+' if sig else '')+',.'+str(n)+'f').replace('-','−')
def tab(y,heads,items,widths,h=17,fs=9,align=(0,),tint=(),hr=(),special=(),headsize=None,pad=4):
    widths=[w*A/sum(widths) for w in widths]
    for i,row in enumerate([heads]+items):
        assert len(row)==len(widths)
        bg=INK if not i else TINT if i in tint else GREY if i%2==0 else WHITE
        ht=max(h,17) if not i else h
        rect(L,y,A,ht,bg)
        pos=L
        for j,(w,t) in enumerate(zip(widths,row)):
            bold=i==0 or j==0 or (i,j) in special
            face='B' if bold else 'R'
            col=WHITE if not i else TEAL if (i,j) in special or (i in tint and j==0) else INK
            size=(headsize or fs) if not i else fs
            if sw(str(t),face,size)>w-2*pad:
                size=(w-2*pad)*size/sw(str(t),face,size)
            assert size>=7.34, (t,size)
            write(pos+pad if j in align else pos+w-pad,y+ht/2+.34*size,t,size,face,col,
                  'left' if j in align else 'right', w-2*pad)
            pos+=w
        y+=ht
        if i in hr:line(y,LINE,.7)
    line(y,MUT,.65)
    return y+9
pairs=load('S1_S2_112.tsv')
assert len(pairs)==112
groups={(int(r['family']),int(r['row']),r['hedef']):r for r in pairs}
def pair_table(y,n,lo,hi,h):
    tag='A' if n==42 else 'B'
    widths=[30,41,43,39,73,121,76,125]
    assert sum(widths)==A
    rect(L,y,A,21,INK)
    pos=L
    for j,(w,txt) in enumerate(zip(widths,['ID','Ref.','Comp.','Test','Daily ΔMAE','Daily p','Weekly ΔMAE','Weekly p'])):
        write(pos+w/2,y+13.4,txt,8.65,'B',WHITE,'center',w-3)
        pos+=w
    y+=21
    for number in range(lo,hi+1):
        day,week=(groups[n,number,t] for t in ('GUN','HAFTA'))
        assert day['ref']==week['ref'] and day['cmp']==week['cmp']
        focus=number==(32 if n==42 else 2)
        rect(L,y,A,h,TINT if focus else GREY if number%2==0 else WHITE)
        if (n==42 and 31<=number<=34) or (n==14 and number<=4):rect(L,y,2,h,TEAL)
        pos=L
        for j,(w,txt) in enumerate(zip(widths,[tag+f'{number:02d}',day['code_A'],day['code_B'],None,
                     fmt(day['ort_fark'],2,True),None,fmt(week['ort_fark'],2,True),None])):
            if j in [3,5,7]:
                for k,attr in enumerate(['p_wilcoxon','p_holm_hedef']):
                    p=(day if j==5 else week)[attr] if j!=3 else ['Raw','Holm'][k]
                    font='B' if j==3 and k==1 else 'R'
                    size=8.15 if j==3 else 9.0
                    write(pos+w/2 if j==3 else pos+w-6,y+(0.25+0.5*k)*h+size*.34,p,size,font,
                          MUT if j==3 or k==0 else INK,'center' if j==3 else 'right',w-9)
            else:
                write(pos+w/2 if j<3 else pos+w-5,y+h/2+3,txt,8.9,'B' if j==0 else 'R',
                      TEAL if j==0 else INK, 'center' if j<3 else 'right',w-7)
            pos+=w
        rect(L+347,y,.52,h,LINE)
        y+=h
        if (n==42 and number in [30,34,36]) or (n==14 and number in [4,9]):line(y,MUT,.54)
    line(y,MUT,.65)
    return y+10
for page,lo,hi in [(1,1,21),(2,22,42)]:
    y=head(page,'S1',f'Family A · 42 comparisons per target   /   A{lo:02d}–A{hi:02d}',
           f'S1  Family A, A{lo:02d}–A{hi:02d}')
    if page==1:
        y=para(y,'The 112 exploratory tests in Tables S1 and S2 are indexed as in Appendix Table X. Both targets are shown for each pair. Two-sided Wilcoxon signed-rank tests were performed on paired MAEs from 256 institutions.',9.35,5)
        y=para(y,'ΔMAE is the comparator mean minus the reference mean, in flows. Negative values favor the comparator. Raw and Holm-adjusted p values are printed at the precision recorded in the statistical output.',9.35,8)
    else:
        y=para(y,'The same 42-test Holm correction applies across both parts of Table S1, separately for each target. Each row reports the difference in macro MAE and both p values for each target. Negative differences favor the comparator.',9.35,6)
        y=para(y,'A22–A30 complete the benchmark comparisons. Local and global models are paired in A31–A34, forecasting strategies in A35–A36, and input resolutions in A37–A42.',9.35,7)
    y=pair_table(y,42,lo,hi,25.15)
    if page==1:
        y=para(y,'A01–A30 compare ten configurations with three references. Model codes are defined on page 3. An exponent such as e-07 means multiplication by 10 to the power of −7.',9,3)
    else:
        y=para(y,'At the 5% level, 25 daily and 32 weekly hypotheses were rejected in family A. The teal bar marks A31–A34, repeated as B01–B04. The shaded R1 comparison is discussed on page 3.',9,3)
    finish(page,y)
y=head(3,'S2','Family B · 14 comparisons per target   /   B01–B14','S2  Family B and shared comparisons')
y=para(y,'Family B was used for Table V because all nine matched local–global comparisons are included in B01–B09. Five comparisons with seasonal persistence (N7) are included in B10–B14. Each target was adjusted separately.',9.5,10)
y=pair_table(y,14,1,14,25.7)
y=sec(y,'Why the R1 inference differs between families')
y=para(y,'For recursive Ridge, daily macro MAE was 4,485.73 flows higher under global training. The paired errors and raw p value are identical in A32 and B02. Holm adjustment depends on the size of the family and the ordered p values within it. The adjusted p value was 0.0861 in A and 0.0304 in B. Only the latter was below 0.05. Both analyses are exploratory. Nine hypotheses per target were rejected in B.',9.4,7)
y=para(y,'The shared pairs are R7 (A31/B01), R1 (A32/B02), H7 (A33/B03) and H1 (A34/B04). Each target has 52 unique pairs. The 112 reported tests represent 104 distinct hypotheses across the two targets.',9.4,10)
y=sec(y,'Model codes and interpretation')
y=para(y,'L and G before the hyphen indicate local and global training. The next letter denotes Ridge (R), histogram-based gradient boosting (H), SARIMA (S), LSTM (L), GRU (G), DLinear (D) or PatchTST (P). N7 repeats the previous week.',9.4,5)
y=para(y,'Suffixes t, h and d denote 10-minute, hourly and daily inputs. Suffixes 7 and 1 denote Direct7 and Recursive1 with daily inputs. Rd includes weekday features. ΔMAE is comparator minus reference. The signed-rank test uses institution-level differences, so its p value does not test the mean difference directly.',9.4,0)
finish(3,y)
y=head(4,'S3','Institution 26 · Monitoring conditions and daily records','S3  Monitoring conditions and daily observations')
y=para(y,'Partial loss of monitoring capacity was reported for May 21–June 4, 2024 [4, p. 5]. Aggregate byte volume and institution-level flow counts measure different quantities. The daily observations below were derived from CESNET-TimeSeries26 [3].',9.55,10)
y=sec(y,'A. Daily observations at institution 26 during the 15-day interval')
dates=load('S3_I26_15.csv')
assert len(dates)==15 and all(x['id_institution']=='26' for x in dates)
items=[[r['date_utc'],r['rank_by_flows'],fmt(r['n_flows'],0),fmt(r['n_packets'],0),fmt(r['n_bytes'],0),
        fmt(r['packets_per_flow'],4),fmt(r['bytes_per_flow'],2)] for r in dates]
y=tab(y,['UTC date','Rank','Flows','Packets','Bytes','Packets/flow','Bytes/flow'],items,[75,36,86,86,101,82,75],17.2,9.0,tint=(6,))
y=para(y,'The 15 largest training counts at institution 26 fell on these dates. The smallest was 152,001,506 flows on June 4. The maximum on the other 616 days was 739,182. Ranks are in descending order of daily flows.',9.45,11)
y=sec(y,'B. Medians of daily totals and ratios')
med={r['']:r for r in load('S3_daily_medians.csv')}
fields=[('panel_bytes','Bytes across all 262 institutions'),('panel_flows','Flows across all 262 institutions'),('others_flows','Flows across the other 261 institutions'),('n_flows','Institution 26, flows'),('n_packets','Institution 26, packets'),('n_bytes','Institution 26, bytes'),('ppf','Institution 26, packets per flow'),('bpf','Institution 26, bytes per flow')]
def median(x,j):
    return fmt(x,4 if j=='ppf' else 2 if j=='bpf' else 1 if Decimal(x)%1 else 0)
items=[[label]+[median(med[k][z],k) for z in ['15_days','616_days']] for k,label in fields]
y=tab(y,['Measure','May 21–June 4 (15 days)','Other 616 training days'],items,[222,165,161],17.4,9.25,tint=(7,),hr=(3,))
y=para(y,'Daily byte and flow records were present on all 631 training dates for 262 of the 269 institutions. Daily sums and ratios were calculated before their medians were taken. The availability of a daily record does not establish complete intraday coverage.',9.45,5)
y=para(y,'The packet-to-flow ratio is consistent with many small recorded flows. The cause of the increase at institution 26 cannot be established without independent measurements or probe logs.',9.45,10)
y=para(y,'[3] J. Koumar, K. Hynek, K. Jeřábek and P. Šiška, CESNET-TimeSeries26, Zenodo, 2026. DOI 10.5281/zenodo.21945629.',8.55,2)
y=para(y,'[4] J. Koumar et al., CESNET-TimeSeries26 dataset description, 2026, p. 5. DOI 10.48550/arXiv.2610.14799.',8.55,0)
finish(4,y)
y=head(5,'S3','Sensitivity to training dates and the forecast cap','S3  Date exclusion and cap sensitivity')
y=para(y,'The original calendar was preserved. Each training example with its target or any of its 1-, 2- or 7-day lags in the 15-day interval was removed. The training set was reduced from 167,698 to 161,780 examples across 269 institutions. Local Ridge, global Ridge and local HGB were refitted with unchanged settings. N7 requires no training.',9.6,10)
y=sec(y,'C. Historical-test macro MAE on the same 5,248 institution-weeks')
s3=[r for r in load('S3_refit.tsv') if r['exclusion']=='masked' and r['period']=='Test']
assert len(s3)==8
s3=sorted(s3,key=lambda r:(r['target'],['L-Rd','G-Rd','L-Hd','N7'].index(r['model'])))
items=[[r['target'],r['model'],fmt(r['original']),fmt(r['refit']),fmt(r['decrease_pct']),fmt(r['change']),f"[{fmt(r['lower95'])}, {fmt(r['upper95'])}]"] for r in s3]
y=tab(y,['Target','Model','Original','Refit','Drop (%)','Change','95% CI for change'],items,[45,42,76,76,52,72,169],19,9.0,align=(0,1),tint=(3,7),hr=(4,))
y=para(y,'Change is refit minus original macro MAE, in flows. A positive percentage drop indicates lower error. Pointwise 95% percentile intervals were obtained from 10,000 paired bootstrap samples of the 256 institutions (seed 47). No multiplicity adjustment was applied to these exploratory intervals.',9.4,6)
y=para(y,'For L-Hd, the daily interval excludes zero and the weekly interval includes zero. Institution 26 accounted for 95.98% of the net daily decrease. Without it, daily macro MAE for L-Hd changed from 181,564.89 to 178,186.94 flows.',9.4,12)
y=sec(y,'D. Institution 26 on January 27, 2026')
y=para(y,'The observed count was 625,425 flows. The forecast ceiling was set at five times the training maximum. That maximum was 513,466,993 flows before date exclusion and 739,182 afterward. The original forecast was below its ceiling.',9.55,9)
scens={'original':'Original','cap_only':'Lower cap only','refit_only':'Refit only','mask':'Refit and lower cap'}
caps=load('S3_cap.tsv')
items=[[scens[r['version']],fmt(r['limit'],0),r['capped'],fmt(r['jan27']),fmt(r['daily_mae']),fmt(r['weekly_mae'])] for r in caps]
y=tab(y,['Intervention','Cap','Clipped days','Jan 27 forecast','Daily MAE','Weekly MAE'],items,[109,90,71,100,83,96],19.5,9.05,tint=(1,))
y=para(y,'The clipping count and daily MAE cover all 161 eligible test days at institution 26. Weekly MAE was calculated from 23 weekly totals. The January 27 column reports the forecast for that date under each intervention.',9.5,11)
y=sec(y,'Interpretation')
y=para(y,'Changing only the cap reduced the January 27 forecast to 3,695,910 flows. After refitting, both cap settings yielded 611,787.28 flows. This comparison separates the effect of imposing a lower ceiling from the sensitivity of the fitted model to the excluded training records. It does not identify the source of the unusual observations.',9.6,2)
finish(5,y)
y=head(6,'S4','Historical-test results for all 37 fixed configurations','S4  All 37 configurations')
y=para(y,'The 22 primary and 15 exploratory configurations are ordered by daily macro MAE. Each institution was weighted equally. D and W denote daily counts and seven-day totals. MAE is reported in flows, SMAPE and WAPE in percent. Model codes are defined on page 3.',9.45,8)
sc=load('S4_macro.csv')
by={(v['code'],v['target']):v for v in sc}
names=[r['code'] for r in sorted([q for q in sc if q['target']=='GUN'],key=lambda q:Decimal(q['mae']))]
assert len(names)==37 and len(by)==74
items=[]
for nm in names:
    row=[nm]
    for target in ('GUN','HAFTA'):
        r=by[nm,target]
        row.extend(fmt(r[x],3 if x=='mase' else 2) for x in ('mae','smape','wape','mase','r2'))
    items.append(row)
hds=['Model']+[d+' '+k for d in ['D','W'] for k in ['MAE','SMAPE','WAPE','MASE','R²']]
y=tab(y,hds,items,[37,63,50,46,44,47,69,50,46,44,51],14.25,8.52,headsize=8.12,pad=3,tint=(1,names.index('N7')+1))
y=para(y,'R² was defined for 256 institutions daily and 253 weekly. The remaining metrics were defined for all 256 institutions. The displayed values are averages of institution-level scores. At a single institution, a negative R² indicates greater squared error than the baseline using its observed mean.',9.2,5)
y=para(y,'L-Rd had the lowest macro MAE for both targets. In the primary comparison with N7, Holm-adjusted p values were 0.00301 daily and 1.000 weekly. N7 had the lowest SMAPE for both targets. Shading identifies L-Rd and N7.',9.2,0)
finish(6,y)
y=head(7,'S5','Validation-based hyperparameter sensitivity','S5  Hyperparameters and epoch sensitivity')
y=para(y,'Seven daily-input configurations were examined after the main comparison. Models were fitted on the first 631 days. One setting per model was selected by minimizing daily macro MAE over 1,484 validation institution-weeks at 255 institutions. The selection was applied to both test targets without refitting on validation data.',9.5,12)
y=sec(y,'A. Daily validation macro MAE for three settings per model')
v=load('S5_validation.csv')
test=load('S5_test.csv')
pick=json.loads((DATA/'S5_selection.json').read_text())
cp=load('S5_checkpoints.csv')
mdls=['L-Rd','G-Rd','L-Hd','G-Ld','G-Gd','G-Dd','G-Pd']
items=[]
em=[]
selrows=[]
for j,nm in enumerate(mdls):
    neural=j>=3
    a=sorted([r for r in v if r['model']==nm and r['epoch']!='4'],key=lambda r:float(r['parameter']))
    assert len(a)==3 and float(min(a,key=lambda r:float(r['daily']))['parameter'])==pick[nm]
    em.append((j+1,2+[float(r['parameter']) for r in a].index(pick[nm])))
    items.append([nm,'Learning rate' if neural else 'L2']+[fmt(r['daily']) for r in a]+[fmt(pick[nm],4 if neural else 0)])
    base=next(r for r in test if r['model']==nm and float(r['parameter'])==(.001 if neural else 1))
    chosen=next(r for r in test if r['model']==nm and r['selected']=='True')
    assert float(chosen['parameter'])==pick[nm]
    selrows.append([nm]+[fmt(r[t]) for t in ['daily','weekly'] for r in (base,chosen)])
y=tab(y,['Model','Parameter','Lower','Reference','Higher','Selected value'],items,[52,99,93,98,94,99],17.3,9.4,align=(0,1),hr=(3,),special=em)
y=para(y,'The L2 grid was 0.1, 1 and 10. The learning-rate grid was 0.0003, 0.001 and 0.003. Bold cells mark the minimum for each model. All three L2 choices reached the upper boundary. Larger values were not evaluated.',9.35,6)
y=para(y,'For each network, validation MAE at epoch 8 was averaged over five seeds. Four architectures, three rates and five seeds yielded 60 CPU fits, each with 137,728 sampled windows and 2,152 updates.',9.35,11)
y=sec(y,'B. Historical-test macro MAE with reference and selected settings on the same CPU')
y=tab(y,['Model','Daily fixed','Daily selected','Weekly fixed','Weekly selected'],selrows,[57,113,118,117,130],17.4,9.35,tint=(1,),hr=(3,))
y=para(y,'The selected and fixed settings coincided for G-Gd and G-Pd. The original network runs in S4 used an NVIDIA L4. The paired CPU runs above isolate the settings comparison from the hardware change.',9.35,10)
y=sec(y,'C. Daily macro MAE at epochs 4 and 8 with the learning rate fixed at 0.001')
items=[]
for nm in mdls[3:]:
    a=sorted([r for r in v if r['model']==nm and float(r['parameter'])==.001],key=lambda r:int(r['epoch']))
    r=next(q for q in cp if q['model']==nm)
    items.append([nm,fmt(a[0]['daily']),fmt(a[1]['daily']),fmt(r['daily_4']),fmt(r['daily_8'])])
y=tab(y,['Model','Validation, epoch 4','Validation, epoch 8','Test, epoch 4','Test, epoch 8'],items,[58,132,132,108,108],17.8,9.25,tint=(3,))
y=para(y,'All four networks had lower validation errors at epoch 4. Only DLinear retained this ordering on the historical test. This retrospective comparison of two checkpoints does not evaluate adaptive early stopping. The historical test had previously been examined.',9.35,0)
finish(7,y)
C.save()
