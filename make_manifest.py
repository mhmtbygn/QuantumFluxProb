"""Write MANIFEST.sha256 for all distributed files and check the step artifacts against complete_verification.json."""
import hashlib, json, os, sys
ROOT=os.path.dirname(os.path.abspath(__file__)); skip={'MANIFEST.sha256'}
lines=[]
for d,_,fs in os.walk(ROOT):
    if '__pycache__' in d: continue
    for f in sorted(fs):
        p=os.path.join(d,f); rel=os.path.relpath(p,ROOT)
        if rel in skip: continue
        lines.append(f"{hashlib.sha256(open(p,'rb').read()).hexdigest()}  {rel}")
open(os.path.join(ROOT,'MANIFEST.sha256'),'w').write('\n'.join(sorted(lines,key=lambda x:x.split('  ')[1]))+'\n')
cv=json.load(open(os.path.join(ROOT,'complete_verification.json'))); bad=[]
for k,v in cv['steps'].items():
    if v.get('artifact') and v.get('sha256'):
        h=hashlib.sha256(open(os.path.join(ROOT,v['artifact']),'rb').read()).hexdigest()
        if h!=v['sha256']: bad.append(v['artifact'])
print(f"manifest: {len(lines)} files; step artifacts checked: {sum(1 for v in cv['steps'].values() if v.get('sha256'))}; mismatches: {bad}")
sys.exit(1 if bad else 0)
