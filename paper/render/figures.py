from shared import *
import os
os.chdir(root)
(root/'fig').mkdir(exist_ok=True)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.size':7.45,'font.family':'DejaVu Sans','axes.labelsize':7.4,'axes.linewidth':.45,'xtick.labelsize':6.5,'ytick.labelsize':6.7,'legend.fontsize':6.8,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#607081','text.color':'#102b40','axes.labelcolor':'#102b40','xtick.color':'#374f5e','ytick.color':'#152f42','pdf.fonttype':42})
colors=['#005c93','#c04404','#16826f']
def tr(a,b):return a if loc=='tr' else b
figdata=load('figure_intervals')
for loc in ['tr','en']:
 for j in range(1,10):
  height=[2.03,2.03,2.14,1.95,2.3,2.54,2.22,2.63,1.48][j-1]
  fig,ax=plt.subplots(figsize=(3.5,height))
  fig.subplots_adjust(left=.18 if j not in (1,2,9) else (.207 if j<3 else .23),right=.963,top=1-.221/height,bottom=.365/height if j!=9 else .209/height)
  ax.set_axisbelow(True);ax.grid(axis='x',color='#dbe3e9',linewidth=.55)
  ax.tick_params(axis='y',length=0,pad=3);ax.tick_params(axis='x',length=2,pad=1.9)
  ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
  ax.xaxis.set_major_formatter(lambda x,pos:('%g'%x).replace('.',tr(',','.')).replace('-','−'))
  names=tr(['Günlük','Haftalık'],['Daily','Weekly'])
  if j<=4:
   s=figdata[figdata.figure==j]
   nn={1:7,2:7,3:12,4:9}[j]
   labels=['Ridge','HGB','SARIMA','LSTM','GRU','DLinear','PatchTST'] if j<3 else ([code(m) for m in s[s.series==0].sort_values('category').model] if j==3 else ['Rd','R7','R1','H7','H1','Ld','Gd','Dd','Pd'])
   if j<3:names=tr(['10 dk','1 saat','1 gün'],['10 min','1 hour','1 day'])
   for k,name in enumerate(names):
    a=s[s.series==k].sort_values('category')
    assert len(a)==nn
    y=np.arange(nn)+(k-(len(names)-1)/2)*(.237 if j<3 else .31)
    ax.errorbar(a.estimate,y,xerr=[a.estimate-a.low,a.high-a.estimate],fmt=['o','s','^'][k],lw=.8,elinewidth=.83,ms=3.1,capsize=0,color=colors[k],mec='white',mew=.27,label=name,zorder=4)
   if j in (1,2):
    ax.set_xlabel(tr('Makro MAE (bin akış)','Macro MAE (thousands of flows)'),labelpad=1.0)
    ax.set_xlim(left=0)
   else:
    ax.axvline(0,color='#71869a',lw=.6);ax.set_xlabel(tr('N7’ye göre beceri (%)','Skill relative to N7 (%)') if j==3 else tr('Global ve yerel MAE farkı (%)','MAE change from local to global (%)'),labelpad=1)
  elif j==9:
   v=load('case26'); y=np.arange(3)
   labels=tr(['Eksik','Fazla ≤ tepe','Fazla > tepe'],['Under','Over ≤ peak','Over > peak'])
   names=tr(['Gün payı','Mutlak hata payı'],['Share of days','Share of absolute error'])
   for k,col in enumerate(['days_pct','error_pct']):
    for ix,n in enumerate(v[col]):
     xp=ix+(k-.5)*.337
     ax.barh(xp,n,color=colors[k],height=.283,label=names[k] if ix==0 else None)
     ax.text(n+1.1,xp,nfmt(n,2,loc)+'%',va='center',size=6.15)
   ax.set_xlim(0,128);ax.set_xticks([0,25,50,75,100])
  else:
   if j==5:
    v=load('seed_variation')
    dat=v[(v['size']==5)&(~v.model.str.startswith('Local_'))].pivot(index='model',columns='target',values='cv_pct')[['GUN','HAFTA']].sort_values('GUN')
    xlabel=tr('Tohumlar arası MAE değişim katsayısı (%)','Coefficient of variation across seeds (%)')
   if j==6:
    v=load('period_GUN');idx=load('ranks_main_panel_GUN').model
    dat=v[v.model.isin(idx)&(v.model!='Naive_7@ortak')].set_index('model')[['validation_skill','test_skill']].sort_values('test_skill',ascending=False)
    names=tr(['Doğrulama','Tarihsel test'],['Validation','Historical test'])
    xlabel=tr('N7’ye göre günlük beceri (%)','Daily skill relative to N7 (%)')
   if j==7:
    dat=load('training_ratios').set_index('model')[['train_mae','test_mae']].sort_values('test_mae')/1000
    names=tr(['Eğitim','Tarihsel test'],['Training','Historical test']);xlabel=tr('Günlük makro MAE (bin akış)','Daily macro MAE (thousands of flows)')
   if j==8:
    dat=pd.concat([load('ranks_main_panel_'+a).set_index('model').wins for a in ['GUN','HAFTA']],axis=1);dat.columns=['D','W'];dat=dat.sort_values(['D','W'],ascending=False)
    xlabel=tr('En düşük MAE’ye sahip kurum sayısı','Institutions with the lowest MAE')
   labels=[code(m) for m in dat.index];y=np.arange(len(dat))
   assert len(dat)=={5:14,6:17,7:13,8:18}[j]
   if j==6:ax.axvline(0,color='#71869a',lw=.6)
   ax.hlines(y,dat.iloc[:,0],dat.iloc[:,1],color='#92a4b7',lw=.9)
   for k in [1,0]:
    ax.scatter(dat.iloc[:,k],y,c=colors[k],marker=['o','s'][k],s=[9,13][k],edgecolors='white',linewidths=.28,label=names[k],zorder=3)
   ax.set_xlabel(xlabel,labelpad=1)
  ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.5,-.5)
  h,lab=ax.get_legend_handles_labels()
  if j in [5,6,7,8]:h=h[::-1];lab=lab[::-1]
  fig.legend(h,lab,ncol=len(names),loc='upper center',bbox_to_anchor=(.55 if j!=9 else .52,1.016),frameon=False,columnspacing=1.4,handlelength=1.4,handletextpad=.48)
  for ext in ('png','pdf'):fig.savefig(f'fig/{loc}{j}.{ext}',dpi=480)
  plt.close(fig)
