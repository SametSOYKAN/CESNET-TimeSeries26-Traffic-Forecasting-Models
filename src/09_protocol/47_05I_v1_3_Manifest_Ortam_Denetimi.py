# -*- coding: utf-8 -*-
"""Read-only preflight for 47.5I v1.3. No raw archive read, model training or test."""
import hashlib
import importlib.metadata as md
import json
import platform
import sys
from pathlib import Path

BASE = Path('/content/drive/MyDrive/Colab Notebooks')
ROOT = BASE / '03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
CODE = BASE / '06_Python_Kodları'
OLD = ROOT / '47_05I_SARIMA_VALIDATION_REPLAY_RESUME'
V12 = ROOT / '47_05I_V1_2_SARIMA_REPLAY_REVIEW_RESUME'
V13 = ROOT / '47_05I_V1_3_SARIMA_RECOVERY_REVIEW_RESUME'
N = ROOT / '47_04N_SARIMA_YAKINSAMA_KURTARMA'
Y = ROOT / '47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
G = ROOT / '47_05G_TEST_ONCESI_PROTOKOL_ADAYI_20261125T231047_069338Z/47_05G_Protokol_Adayi.json'
ARCHIVE_SHA = '1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'
G_SHA = 'b80d6d6035d44213315d5075cc833cee7825bbd157b82d91e637b8b62237d64c'
TARGETS = [(148,'10_minutes'),(153,'1_day'),(192,'10_minutes'),(284,'10_minutes'),(284,'1_hour')]
PACKAGES = ['numpy','pandas','scipy','statsmodels']

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def js(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def diff(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        for k in sorted(set(a)|set(b)):
            p = f'{path}.{k}' if path else k
            if k not in a: yield (p,'<missing>',b[k])
            elif k not in b: yield (p,a[k],'<missing>')
            else: yield from diff(a[k],b[k],p)
    elif a != b:
        yield (path,a,b)

def version(p):
    try: return md.version(p)
    except md.PackageNotFoundError: return '<not installed>'

def main():
    # Exactly the fields constructed by v1.3 immediately before its failing check.
    saved = js(OLD/'47_05I_Manifest.json')
    versions = {p:version(p) for p in PACKAGES}
    current = dict(candidate_sha256=G_SHA,archive_sha256=ARCHIVE_SHA,
        code_sha256=sha(CODE/'47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py'),
        source_47H_sha256=sha(CODE/'47_05H_Ridge_HGB_Dogrulama_Tekrar_Uretimi.py'),
        train_record_sha256=sha(N/'47_04N_Birlesik_egitim.tsv'),
        recovery_hashes={str(p):sha(p) for i,s in sorted(TARGETS) for p in [N/'optimizer_kayitlari'/f'kurum_{i:03d}_{s}.json']},
        ids=sorted(map(int,js(Y/'47_04Y_Protokol.json')['train_ids'])),
        versions=versions,python=platform.python_version(),atol=1e-3,rtol=1e-9,test_authorized=False)
    print('=== 47.5I v1.3 MANIFEST PREFLIGHT | READ ONLY ===')
    print('Python executable:',sys.executable)
    print('=== SAVED VS CURRENT VERSIONS ===')
    for p in ['python']+PACKAGES:
        a,b=(saved.get('python'),current['python']) if p=='python' else (saved.get('versions',{}).get(p),versions[p])
        print(f'{p:12s} saved={a} | current={b} | {"MATCH" if a==b else "MISMATCH"}')
    differences=list(diff(saved,current))
    print('=== ALL MANIFEST DIFFERENCES ===')
    for key,a,b in differences:
        print(key,'| saved:',json.dumps(a,ensure_ascii=False),'| current:',json.dumps(b,ensure_ascii=False))
    if not differences: print('NONE')
    print('Candidate actual SHA256:',sha(G),'| expected:',G_SHA)
    print('=== EXISTING RECORD COUNTS (not revalidated) ===')
    names=[]
    for label,folder in [('original',OLD),('v1.2',V12),('v1.3',V13)]:
        records=sorted((folder/'models').glob('*.json'))
        names.extend(p.name for p in records)
        print(label,len(records))
        error=folder/'47_05I_Last_Error.json'
        if error.is_file():
            e=js(error);print(' last error:',e.get('kurum_id'),e.get('olcek'),str(e.get('error',''))[-400:])
    print('Unique record names:',len(set(names)),'| duplicates:',len(names)-len(set(names)),'| remaining by count:',807-len(set(names)))
    print('Saved package requirements (information only):', ' '.join(f'{p}=={saved.get("versions",{}).get(p)}' for p in PACKAGES))
    print('STATUS:', 'MANIFEST_FIELDS_MATCH' if not differences else 'MANIFEST_MISMATCH')
    print('No files modified; no archive opened; no training; no test authorization.')

if __name__=='__main__':
    main()
