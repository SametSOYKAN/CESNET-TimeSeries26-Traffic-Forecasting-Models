from shared import *
import os
os.chdir(root)
(root/'deliver').mkdir(exist_ok=True)
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.pagesizes import letter
fontdir=Path(os.environ.get('LIBERATION_SANS_DIR','/usr/share/fonts/truetype/liberation/'))
for x,style in [('S','Regular'),('B','Bold')]:
 font=fontdir/f'LiberationSans-{style}.ttf'
 if not font.is_file():
  raise FileNotFoundError('Set LIBERATION_SANS_DIR to the folder containing LiberationSans-Regular.ttf and LiberationSans-Bold.ttf')
 pdfmetrics.registerFont(TTFont(x,str(font)))
from reportlab.pdfbase.pdfmetrics import stringWidth
W,H=letter;L=38;R=W-L;span=R-L;ink='#112B42';muted='#334F65';accent='#006552';soft='#DFEFEA';shade='#F1F5F8';gray='#D1DFE6';white='#FFFFFF'
def at(x,y,s,fs=9,f='S',col=ink,right=0):
 c.setFillColor(HexColor(col));c.setFont(f,fs);(c.drawRightString if right else c.drawString)(x,y,str(s))
def rule(y,thick=.48,col=gray):
 c.setStrokeColor(HexColor(col));c.setLineWidth(thick);c.line(L,y,R,y)
def header(i,title):
 global y
 c.bookmarkPage('S'+str(i));c.addOutlineEntry('S'+str(i)+'   '+title,'S'+str(i))
 at(L,H-35,'CESNET-TimeSeries26     /     '+b('EK MALZEME','SUPPLEMENTARY MATERIAL'),8.5,'B',muted)
 at(R,H-35,'Samet Soykan   ·   Filiz Ersöz',8.5,'S',muted,1);rule(H-46,1.3,ink)
 at(L,H-73,'S'+str(i),17,'B',accent);at(L+34,H-73,title,16,'B')
 assert stringWidth(title,'B',16)<span-34
 y=H-92
 rule(39,.8);at(L,24,b('Tarihsel test   /   Kurum düzeyinde eşleştirilmiş değerlendirme','Historical test   /   Paired evaluation across institutions'),8,'S',muted)
 at(R,24,f'  {i}  /  5',9,'B',ink,1)
def end():
 print(l,'bottom',y);assert y>=40;c.showPage()
def para(s,size=9.3,gap=6):
 global y
 for line in simpleSplit(s,'S',size,span-1):
  at(L,y,line,size,'S',muted);y-=size*1.282
 y-=gap
def section(s):
 global y
 at(L,y,s,10.8,'B',accent)
 y-=9.7
def grid(rows,weights,leading=15.8,size=8.5,left=(0,),highlight=(),cells=(),mid=(),head=None):
 global y
 ws=np.array(weights,dtype=float);ws*=span/sum(ws)
 for i,row in enumerate(rows):
  assert len(row)==len(ws)
  c.setFillColor(HexColor(ink if i==0 else soft if i in highlight else shade if i%2==0 else white))
  c.rect(L,y-leading,span,leading,stroke=0,fill=1)
  x=L
  for j,(s,wid) in enumerate(zip(row,ws)):
   s=str(s);font='B' if i==0 or j==0 or i in highlight or (i,j) in cells else 'S'
   fs=(head or size) if i==0 else size
   fs=min(fs,fs*(wid-6.6)/max(1,stringWidth(s,font,fs)))
   if fs<6.64:print('SMALL',fs,s)
   at(x+3.3 if j in left else x+wid-3.3,y-leading/2-fs*.34,s,fs,font,white if i==0 else accent if i in highlight or (i,j) in cells else ink,j not in left)
   x+=wid
  y-=leading
  if i in mid:rule(y,.55)
 rule(y,.7,ink)
 y-=15
def fmt(v,prec=2,sign=False):return nfmt(float(v),prec,l,sign)
def pv(x):
 v=float(x)
 if v==1: return fmt(v,4)
 if v<.0001:
  t=f'{v:.4e}'
  return (t.replace('.',',') if l=='tr' else t).replace('e-0','e-')
 return fmt(v,6)
def family(n):
 global y
 h='A' if n==42 else 'B'
 header(1 if n==42 else 2,b(f'{h} ailesi  /  Hedef başına {n} karşılaştırma',f'Family {h}  /  {n} comparisons per target'))
 para(b('Δ, karşılaştırılan modelin makro MAE’sinden referansın makro MAE’si çıkarılarak hesaplandı. Negatif fark, karşılaştırılan modelin daha düşük hatasını gösterir. İki yönlü Wilcoxon testleri 256 kurumda eşleştirildi. Holm düzeltmesi her ailede her hedef için ayrı uygulandı.', 'Δ is the comparator’s macro MAE minus the reference model’s macro MAE, in flows. Negative values favor the comparator. Two-sided Wilcoxon signed-rank tests used 256 paired institutions. Holm correction was applied separately by family and target.'),9)
 rows=[b(['Kod','Referans','Karş.','Günlük Δ','Ham p','Holm p','Haftalık Δ','Ham p','Holm p'],['ID','Reference','Comp.','Daily Δ','Raw p','Holm p','Weekly Δ','Raw p','Holm p'])]
 q=df[df.family==str(n)]
 for i,(d,w) in enumerate(zip(q.loc[q.hedef=='GUN'].itertuples(),q.loc[q.hedef=='HAFTA'].itertuples()),1):
  assert (d.ref,d.cmp,d.row)==(w.ref,w.cmp,w.row) and i==int(d.row)
  row=[h+f'{i:02}',d.code_A,d.code_B]
  for pair in [d,w]:row.extend([fmt(pair.ort_fark,2,1),pv(pair.p_wilcoxon),pv(pair.p_holm_hedef)])
  rows.append(row)
 grid(rows,[29,48,37,72,54,54,76,54,54],12.45 if n==42 else 15.8,8.05 if n==42 else 8.45,left=(0,1,2),highlight=(32 if n==42 else 2,),mid=(30,34,36) if n==42 else (9,))
 if n==42:
  para(b('A01–A30 üç referansla yapılan karşılaştırmalardır. A31–A34 yerel ve global eğitimi, A35–A36 tahmin stratejisini, A37–A42 girdi çözünürlüğünü karşılaştırır. %5 düzeyinde günlük 25 ve haftalık 32 hipotez reddedildi.', 'A01–A30 use three benchmark models. A31–A34 compare local and global training, A35–A36 compare strategies and A37–A42 compare input resolutions. At 5%, 25 daily and 32 weekly hypotheses were rejected.'),8.5)
  para(b('Renkli satır aynı günlük R1 karşılaştırmasının B02’deki karşılığıdır. Tam hassasiyetteki değerler S1_S2_112.tsv dosyasındadır. Kodlar için S2’ye bakınız.', 'The highlighted row is also reported as B02. S1_S2_112.tsv retains the recorded precision for both tables. Model codes are defined on S2.'),8.5)
 else:
  para(b('Tablo V’in sorusu, dokuz eşleşmede yerel ve global eğitimin karşılaştırılmasıdır. Dokuzunun tamamı B01–B09’dadır. B10–B14 aynı ailedeki beş Naif-7 kontrolüdür. Her iki hedefte dokuzar hipotez reddedildi. Bu aile keşifseldir.', 'Table V addresses all nine matched local–global contrasts, covered by B01–B09. B10–B14 are five controls against seasonal persistence. Nine hypotheses were rejected for each target. Family B is exploratory.'),9.1,11)
  section(b('Aynı verilerle yapılan dört ortak karşılaştırma','Four shared contrasts use the same observations'))
  qq=[b(['Çift','A / B','Günlük ham p','Günlük A','Günlük B','Haftalık A','Haftalık B'],['Pair','A / B','Daily raw p','Daily A','Daily B','Weekly A','Weekly B'])]
  for idx in range(4):
   def val(n,tg):
    return df[(df.family==str(n))&(df.hedef==tg)&(df.row==str(idx+(31 if n==42 else 1)))].iloc[0]
   z=val(42,'GUN')
   qq.append([z.code_A[2:],f'A{idx+31} / B0{idx+1}',pv(z.p_wilcoxon)]+[pv(val(n,t).p_holm_hedef) for t in ['GUN','HAFTA'] for n in [42,14]])
  grid(qq,[30,54,65,59,59,59,59],16,8.65,left=(0,1),highlight=(2,))
  para(b('A ve B sütunları Holm düzeltmeli p değerleridir. R1’in günlük ham p değeri aynıdır. A32’de 0,0861 ve B02’de 0,0304 elde edildi. Bu çiftte %5 kararı aileye duyarlıdır. Dört ortak çift tekilleştirilince hedef başına 52 farklı çift, iki hedefte 104 farklı hipotez kalır. Her düzeltmeyi gösteren iki tabloda 112 sonuç vardır.', 'Columns A and B give Holm-adjusted p values. For daily R1 the same raw p value yields 0.0861 in A32 and 0.0304 in B02. The decision at 5% depends on family membership. Removing four duplicates gives 52 pairs per target and 104 distinct hypotheses over both targets. Both adjustments are retained in the 112 reported results.'),9.2,11)
  section(b('Model kodlarının okunması','Reading model codes'))
  y-=5
  para(b('İlk harf yerel (L) veya global (G) eğitimi belirtir. Kısa çizgiden sonra R Ridge, H HGB, S SARIMA, L LSTM, G GRU, D DLinear ve P PatchTST anlamına gelir. N7 önceki haftayı tekrarlar.', 'The prefix L or G denotes local or global training. After the hyphen, R denotes Ridge, H HGB, S SARIMA, L LSTM, G GRU, D DLinear and P PatchTST. N7 repeats the previous week.'),9.2,3)
  para(b('t, h ve d sırasıyla 10 dakika, saat ve gün girdisini gösterir. 7 ve 1 günlük girdili Direct7 ve Recursive1 stratejileridir. Rd takvim bilgili Ridge’dir. L-R1 / G-R1, yedi günlük geçmişi kullanan iki özyinelemeli Ridge modelini eşleştirir.', 'Suffixes t, h and d indicate 10-minute, hourly and daily inputs. Suffixes 7 and 1 denote Direct7 and Recursive1 with daily inputs. Rd is Ridge with weekday features. L-R1 / G-R1 pairs recursive Ridge models using the preceding seven days.'),9.2)
 end()
def measurement():
 header(3,b('Kurum 26  /  Ölçüm dönemi ve tahmin sınırı','Institution 26  /  Monitoring period and forecast cap'))
 para(b('Koumar vd. [4, s. 5] 21 Mayıs–4 Haziran 2024’te ölçüm kapasitesindeki kısmi kaybı bayt hacmi üzerinden bildirmiştir. Aşağıdaki günlük medyanları CESNET3 kayıtlarından [3] hesapladık. Kaynak numaraları ana makaledeki gibidir.', 'Koumar et al. [4, p. 5] report partial loss of monitoring capacity on May 21–June 4, 2024 using byte volume. We computed the daily medians below from CESNET3 records [3]. Reference numbers follow the article.'),9.4,9)
 section(b('A. Günlük kayıtların medyanları','A. Medians of daily observations'))
 m=pd.read_csv('supplement/S3_daily_medians.csv',index_col=0)
 data=[b(['Ölçüm','21 Mayıs–4 Haziran (15 gün)','Diğer 616 gün'],['Measure','May 21–June 4 (15 days)','Other 616 days'])]
 for key,tr,en,k in [('panel_bytes','262 kurumun toplam baytı','Bytes summed over 262 institutions',0),('panel_flows','262 kurumun toplam akışı','Flows summed over 262 institutions',1),('others_flows','Kurum 26 dışındaki 261 kurumun akış toplamı','Flows summed over the other 261 institutions',0),('n_flows','Kurum 26, akış','Institution 26, flows',0),('n_bytes','Kurum 26, bayt','Institution 26, bytes',1),('n_packets','Kurum 26, paket','Institution 26, packets',0),('ppf','Kurum 26, paket/akış','Institution 26, packets per flow',4),('bpf','Kurum 26, bayt/akış','Institution 26, bytes per flow',2)]:
  data.append([b(tr,en)]+[fmt(v,k if k!=1 or v!=int(v) else 0) for v in m.loc[key]])
 grid(data,[225,146,133],16.2,9,highlight=(4,7),mid=(3,))
 para(b('269 eğitim kurumunun 262’sinde 631 UTC gününün tamamında akış ve bayt kaydı vardı. Her gün için önce toplamları veya oranları, ardından dönem medyanını hesapladık. Buradaki 616 gün, 15 tarih dışındaki günlük gözlemlerdir. Üç çözünürlükte tamlık koşulu uygulanmadı.', 'Of 269 training institutions, 262 had daily byte and flow records on all 631 UTC dates. We formed totals or ratios each day, then took medians. The 616 days are the complement of the 15 dates in the daily series. This selection does not require complete intraday records.'),9.1,4)
 para(b('Kurum 26’nın bu 15 gündeki en düşük değeri bile (4 Haziran, 152.001.506 akış) diğer 616 günün en yüksek değerini (739.182) aştı. Günlük akış, paket ve bayt sayıları S3_I26_15.csv dosyasındadır. Bu örüntü çok sayıda küçük akışla uyumludur. Trafik değişimi, kayıt üretimi ve ölçüm hatası ancak bağımsız ölçümler veya sonda günlükleriyle ayırt edilebilir.', 'Even the smallest count at institution 26 in the 15 days (152,001,506 on June 4) exceeded the largest on the other 616 days (739,182). The daily counts are in S3_I26_15.csv. The pattern is compatible with many small flows. Attributing it to traffic, record generation or measurement would require independent observations or probe logs.'),9.1,11)
 section(b('B. 15 günün eğitimden çıkarılması, tarihsel testte makro MAE','B. Historical-test macro MAE after excluding 15 training dates'))
 m=pd.read_csv('supplement/S3_refit.tsv',sep='\t').query("period=='Test' and exclusion=='masked'")
 data=[b(['Model','Günlük eski','Günlük yeni','Düşüş (%)','Haftalık eski','Haftalık yeni','Düşüş (%)'],['Model','Daily base','Daily refit','Drop (%)','Weekly base','Weekly refit','Drop (%)'])]
 for a in ['L-Rd','G-Rd','L-Hd','N7']:
  row=[a]
  for t in ['Daily','Weekly']:
   d=m[(m.model==a)&(m.target==t)].iloc[0]
   row.extend([fmt(d.original),fmt(d.refit),fmt(abs(d.decrease_pct))])
  data.append(row)
 grid(data,[45,75,75,53,80,80,53],16,8.75,highlight=(3,))
 para(b('Hedef veya gecikmelerden biri bu tarihlere denk geliyorsa örnek çıkarıldı. 167.698 eğitim satırının 161.780’i kaldı. Üç model yeniden eğitildi. N7 eğitim gerektirmez. Aynı 5.248 kurum-haftada L-Hd’nin günlük net MAE azalmasının %95,98’i Kurum 26’ya aitti. Kurum 26 çıkarıldığında L-Hd 181.564,89’dan 178.186,94’e geriledi.', 'Removing rows with a target or lag on those dates retained 161,780 of 167,698 training rows. Three models were refitted. N7 requires no fitting. On the same 5,248 institution-weeks, institution 26 contributed 95.98% of the net daily L-Hd improvement. Excluding it, L-Hd changed from 181,564.89 to 178,186.94.'),9.2,10)
 section(b('C. Kurum 26 için L-Hd tahmini, 27 Ocak 2026','C. L-Hd forecast for institution 26 on January 27, 2026'))
 cap=pd.read_csv('supplement/S3_cap.tsv',sep='\t')
 data=[b(['Uygulama','Üst sınır','Kırpılan gün','Tahmin','Günlük MAE'],['Intervention','Cap','Days clipped','Forecast','Daily MAE'])]
 for j,v in enumerate(cap.itertuples()):
  data.append([b(['Özgün','Yalnız sınır','Yalnız yeniden eğitim','Her ikisi'][j],['Original','Cap only','Refit only','Both'][j]),fmt(v.limit,0),str(v.capped),fmt(v.jan27),fmt(v.daily_mae)])
 grid(data,[125,96,78,99,89],15.5,8.9)
 para(b('Gerçek değer 625.425 akıştı. Kırpılan gün sayısı ve MAE, kurumun 161 test gününe aittir. Sınır, eğitim maksimumunun beş katıdır. En yüksek eğitim değeri 513.466.993’ten 739.182’ye düştü. İlk tahmin özgün sınırı aşmadı.', 'The observed count was 625,425. Clipped days and MAE refer to all 161 test days at this institution. The cap was five times the training maximum, which fell from 513,466,993 to 739,182. The original forecast was below its cap.'),9.2)
 end()
def macro():
 header(4,b('37 yapılandırmanın tarihsel test sonuçları','Historical test results for all 37 configurations'))
 para(b('Modeller günlük makro MAE’ye göre sıralandı. Her iki hedefte de 256 kuruma eşit ağırlık verildi. MAE akış sayısı, SMAPE ve WAPE yüzde, MASE ve R² birimsizdir. G ve H günlük ve haftalık hedefleri belirtir.', 'Rows are ordered by daily macro MAE. Each of 256 institutions has equal weight on both targets. MAE is in flows, SMAPE and WAPE in percent. MASE and R² are dimensionless. D and W denote daily and weekly targets.'),9.3,8)
 m=load('macro');m['name']=m.model.map(code)
 data=[['Model']+[i+' '+j for i in b('GH','DW') for j in ['MAE','SMAPE','WAPE','MASE','R²']]]
 counts=load('defined_counts')
 assert len(m)==74 and len(set(m.name))==37
 assert (counts[counts.target=='HAFTA'].r2==253).all()
 m.sort_values('mae',inplace=True)
 for a in m.loc[m.target=='GUN','name']:
  row=[a]
  for t in ('GUN','HAFTA'):
   d=m[(m.name==a)&(m.target==t)].iloc[0]
   row.extend([fmt(d.mae),fmt(d.smape),fmt(d.wape),fmt(d.mase,3),fmt(d.r2)])
  data.append(row)
 grid(data,[36,64,43,43,40,47,70,43,43,40,49],13.55,7.75,highlight=(1,30),head=7.4)
 para(b('R² kurum bazında hesaplandı. Günlük 256 ve haftalık 253 kurumda tanımlıydı. R² için negatif değerler, aynı kurumun gerçekleşen test ortalamasının sabit tahmin olarak kullanılmasından daha yüksek karesel hataya karşılık gelir. Diğer ölçütler 256 kurumda tanımlıdır.', 'R² was computed separately per institution and was defined for 256 institutions daily and 253 weekly. A negative institutional R² denotes a larger squared error than a constant prediction equal to that institution’s observed test mean. All other metrics were defined at every institution.'),9.1)
 para(b('Vurgulu satırlar L-Rd ve N7’dir. 18 ana model ve dokuz strateji modeli beş ortak yapılandırma içerir. Bunlar 22 birincil yapılandırmayı oluşturur. Ek 15 yapılandırma keşifseldir. Sabit ayarlar korunmuştur. Doğrulamayla ayar seçiminin sonuçları S5’te ayrıca gösterilmiştir.', 'The highlighted rows are L-Rd and N7. The 18 main and nine strategy entries share five configurations, giving 22 primary configurations. A further 15 are exploratory. These results retain the fixed settings. S5 reports validation-based selection separately.'),9.1)
 end()
def sensitivity():
 header(5,b('Doğrulama hatasına göre ayar seçimi','Validation-based hyperparameter selection'))
 para(b('Günlük veriyle eğitilen yedi modelde birer parametrenin üç değeri sınandı. Eğitim 631 günle sınırlıydı. Seçim ölçütü 255 kurumun 1.484 kurum-haftasındaki günlük makro MAE idi. Seçilen ayar ek eğitim yapılmadan iki hedefte de kullanıldı. Tarihsel test daha önce incelendiğinden bu kontrol keşifseldir.', 'For each of seven daily-input models, one parameter took three values. Fits used only the 631 training days. Selection minimized daily macro MAE over 1,484 validation institution-weeks at 255 institutions. The same setting was used for both targets without further fitting. Prior inspection of the historical test makes this check exploratory.'),9.4,10)
 section(b('A. Doğrulama döneminde günlük makro MAE','A. Daily validation macro MAE'))
 v=pd.read_csv('supplement/S5_validation.csv');t=pd.read_csv('supplement/S5_test.csv');u=pd.read_csv('supplement/S5_checkpoints.csv');sel=json.loads(Path('supplement/S5_selection.json').read_text())
 mds=['L-Rd','G-Rd','L-Hd','G-Ld','G-Gd','G-Dd','G-Pd']
 data=[b(['Model','Parametre','Alt değer','Sabit ayar','Üst değer','Seçilen ayar'],['Model','Parameter','Lower','Reference','Higher','Selected value'])]
 hl=[]
 for j,md in enumerate(mds):
  a=v[(v.model==md)&(v.epoch!=4)].sort_values('parameter')
  assert len(a)==3 and a.loc[a.daily.idxmin()].parameter==sel[md]
  hl.append((j+1,list(a.parameter).index(sel[md])+2))
  data.append([md,'L2' if j<3 else b('Öğrenme hızı','Learning rate')]+[fmt(x) for x in a.daily]+[fmt(sel[md],0 if j<3 else 4)])
 grid(data,[46,75,79,79,79,77],15.7,8.9,left=(0,1),mid=(3,),cells=hl)
 para(b('L2 katsayıları sırasıyla 0,1, 1 ve 10, öğrenme hızları 0,0003, 0,001 ve 0,003’tür. Ağların 8. turdaki hataları beş tohumda ortalandı. Ağ başına üç ayar ve beş tohumla 60 CPU eğitimi yapıldı. Her ağda 137.728 pencere çekimi ve 2.152 güncelleme kullanıldı. Üç L2 seçimi de taramanın üst sınırındadır.', 'L2 penalties were 0.1, 1 and 10. Learning rates were 0.0003, 0.001 and 0.003. Neural errors at epoch 8 were averaged over five seeds. Three settings and five seeds for each of four networks gave 60 CPU fits, each using 137,728 window draws and 2,152 updates. All three L2 choices lie at the upper grid boundary.'),9.2,10)
 section(b('B. Tarihsel testte sabit ve seçilen ayarlar, aynı CPU ortamı','B. Historical test with fixed and selected settings on the same CPU'))
 data=[b(['Model','Günlük sabit','Günlük seçilen','Haftalık sabit','Haftalık seçilen'],['Model','Daily fixed','Daily selected','Weekly fixed','Weekly selected'])]
 for j,md in enumerate(mds):
  b0=t[(t.model==md)&(t.parameter==(1. if j<3 else .001))].iloc[0]
  s0=t[(t.model==md)&(t.selected)].iloc[0]
  data.append([md]+[fmt(x) for x in [b0.daily,s0.daily,b0.weekly,s0.weekly]])
 grid(data,[52,98,98,98,98],15.6,9,highlight=(1,))
 para(b('Karşılaştırmada 256 kurum ve 5.248 kurum-hafta sabit tutuldu. G-Gd ve G-Pd için başlangıç ayarı seçildi. CPU ve L4 koşularının sonuçları farklıdır. Örneğin G-Pd’nin sabit günlük hatası CPU’da 169.288,98, ana karşılaştırmada NVIDIA L4’te 169.052,55’tir.', 'The comparison used the same 256 institutions and 5,248 institution-weeks. G-Gd and G-Pd retained the reference learning rate. CPU and original GPU scores differ. For example, fixed daily G-Pd MAE was 169,288.98 on CPU and 169,052.55 on the NVIDIA L4 in the original comparison.'),9.15,10)
 section(b('C. Öğrenme hızı 0,001 iken günlük makro MAE','C. Daily macro MAE at a learning rate of 0.001'))
 data=[b(['Model','Doğrulama 4. tur','Doğrulama 8. tur','Test 4. tur','Test 8. tur'],['Model','Validation, epoch 4','Validation, epoch 8','Test, epoch 4','Test, epoch 8'])]
 for md in mds[3:]:
  f=v[(v.model==md)&(v.parameter==.001)].sort_values('epoch');p=u[u.model==md].iloc[0]
  data.append([md]+[fmt(x) for x in [*f.daily,p.daily_4,p.daily_8]])
 grid(data,[45,99,99,91,91],16,8.9,highlight=(3,))
 para(b('Dört ağda da 4. turdaki doğrulama hatası daha düşüktü. Testte aynı sonuç yalnızca DLinear’da görüldü. Bu iki turun karşılaştırması, her turda doğrulama yaparak erken durdurma veya öğrenme hızıyla tur sayısının ortak taraması anlamına gelmez. Sonuçlar yedi model ve bu ayarlarla sınırlıdır.', 'All four networks had lower validation errors at epoch 4. Only DLinear also did so in the test. This two-checkpoint contrast does not evaluate continuous early stopping or jointly tune epoch and learning rate. Conclusions are limited to these seven models and grids.'),9.2)
 end()
for l in ['tr']:
 def b(tr,en):return tr if l=='tr' else en
 c=canvas.Canvas(f'deliver/CESNET_TNSM_S1_S5_{l.upper()}.pdf',pagesize=letter,pageCompression=1)
 c.setTitle('CESNET-TimeSeries26  |  '+b('Ek Tablolar S1–S5','Supplementary Tables S1–S5'));c.setAuthor('Samet Soykan, Filiz Ersöz')
 family(42);family(14);measurement();macro();sensitivity();c.save()
