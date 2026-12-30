"""Offline paired analyses. Run from any directory with Python 3.10+."""
import csv, json, math
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as Row
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
R = ROOT/'results'

def read(name):
    with (R/name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (R/name).open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def config(k):
    return k if k.startswith('D') else 'Top-'+str(int(k[1:3]))+('+A' if k.endswith('A') else '')

B='Top-8'
fixed=[config(x) for x in json.loads((R/'config.json').read_text())['cfg']]
dyn=['D'+str(i) for i in range(1,9)]
allcfg=fixed+dyn
six=[B,'Top-12','Top-16','D2','D3','D7']
four=[B,'Top-12','Top-16','D2']
rows=[]
groups=defaultdict(list)
for d in read('trials.csv'):
    for k in 'item seed_id family domain level correct input generated think'.split():
        d[k]=int(d[k])
    d['seconds']=float(d['seconds'])
    x=Row(**d)
    rows.append(x)
    groups[x.split,x.config,x.strategy].append(x)

def get(c,split='main',mode='high'):
    return groups[split,c,mode]

def score(a):
    return sum(x.correct for x in a)

def time(a):
    return sum(x.seconds for x in a)

def pairs(a,b):
    index={(x.item,x.seed_id):x for x in b}
    assert len(index)==len(b)
    return [(x,index[x.item,x.seed_id]) for x in a if (x.item,x.seed_id) in index]

def compare(a,b):
    p=pairs(a,b)
    return [len(p),sum(x.correct>y.correct for x,y in p),sum(x.correct<y.correct for x,y in p)]

def quant(a,p):
    t=sorted(x.think for x in a)
    i=(len(t)-1)*p
    return t[int(i)]+(i-int(i))*(t[math.ceil(i)]-t[int(i)])

def bydomain(a):
    return [score([x for x in a if x.domain==i]) for i in range(1,11)]

def summary(c):
    a=get(c)
    r=get(c,'repeat')
    old={x.item:x.correct for x in a}
    tail=[x for x in a if x.think>16384]
    n,g,l=compare(a,get(B))
    assert n==len(a) and len(old)==n
    return dict(config=c,n=n,correct=score(a),gains=g,losses=l,
        **{'C'+str(i):v for i,v in enumerate(bydomain(a),1)},
        **{'L'+str(i):score([x for x in a if x.level==i]) for i in range(4)},
        repeat_n=len(r),repeat_ok=score(r),repeat_flips=sum(x.correct!=old[x.item] for x in r),
        changed_items=len({x.item for x in r if x.correct!=old[x.item]}),
        mean=mean(x.think for x in a),p50=quant(a,.50),p95=quant(a,.95),p99=quant(a,.99),
        **{'gt'+str(m)+'k':sum(x.think>m*1024 for x in a) for m in (8,16,32,64)},
        wrong_long=len(tail)-score(tail),context=sum(x.stop=='context' for x in a),
        incomplete=sum(x.stop!='eos' for x in a),tail_pct=100*time(tail)/time(a),
        seconds=time(a),sec_ok=time(a)/score(a))

S={c:summary(c) for c in allcfg}
def arm(c,split):
    a,b=[get(c,split,m) for m in ('high','8192')]
    n,g,l=compare(b,a)
    assert len(a)==len(b)==n
    return dict(split=split,config=c,n=n,high=score(a),cap=score(b),gains=g,losses=l,
        high_think=sum(x.think for x in a),cap_think=sum(x.think for x in b),
        high_s=time(a),cap_s=time(b),high_long=sum(x.think>16384 for x in a),
        cap_long=sum(x.think>16384 for x in b),hits=sum(x.budget_hit=='1' for x in b))

arms=[arm(c,s) for s in ('think','historical','sealed') for c in six]
pressure=[]
for c in four:
    for n in (1024,131072,258048):
        a=get(c,'pressure-'+str(n))
        assert len(a)==6 and all(x.input==n for x in a)
        pressure.append(dict(config=c,input=n,correct=score(a),seconds=time(a)/len(a)))
hist=defaultdict(Counter)
for x in read('routing.csv'):
    hist[x['config'],x['phase']][int(x['k'])]+=int(x['count'])
routing=[]
for (c,m),h in sorted(hist.items()):
    n=sum(h.values())
    routing.append(dict(config=c,phase=m,events=n,mean=sum(k*v for k,v in h.items())/n,
                        **{'k'+str(i):100*h[i]/n for i in range(8,17)}))

def influence():
    a=[x for x in rows if x.split=='think' and x.strategy=='high']
    b=[x for x in rows if x.split=='think' and x.strategy=='8192']
    hot={x.item for x in a if x.think>16384}
    assert len(hot)==4
    out=[]
    for flag in (True,False):
        u,v=([x for x in r if (x.item in hot)==flag] for r in (a,b))
        out.append(dict(items=len({x.item for x in u}),n=len(u),high=score(u),cap=score(v),
                        high_s=time(u),cap_s=time(v),saving_share=100*(time(u)-time(v))/(time(a)-time(b))))
    return out

if __name__=='__main__':
    assert Counter(x.stage for x in rows)=={'2':12400,'3':9600,'2x':2420,'3x':1320,'4':2232,'5':2400,'4p':72}
    assert len({(x.stage,x.split,x.config,x.strategy,x.item,x.seed_id) for x in rows})==30444
    for c,s in S.items():
        assert (s['n'],s['repeat_n'])==((400,0) if c=='Top-16+A' else (1000,200))
        if s['repeat_n']:
            assert set(Counter(x.item for x in get(c,'repeat')).values())=={2}
    for x in read('matrices/tables-23/5.3.csv'):
        if (x['split'],x['difficulty'],x['domain'])==('main','-1','0'):
            s=S[config(x['config'].split('_')[0])]
            for k,j in [('correct','correct'),('p99','p99'),('very_long','gt16k'),('seconds','seconds')]:
                assert math.isclose(float(x[k]),s[j])
    public=[s.copy() for s in S.values()]
    for s in public:
        if not s['repeat_n']:
            for key in 'L1 L2 L3 repeat_ok repeat_flips changed_items'.split():
                s[key]=''
    for name,data in [('main',public),('arms',arms),('pressure',pressure),
                      ('routes',routing),('influence',influence())]:
        save(name+'.csv',data)
    print('Checked 30,444 records. Rebuilt five summaries.')
