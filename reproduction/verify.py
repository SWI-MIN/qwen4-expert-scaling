"""Rebuild every held-out comparison, including confidence limits and Holm adjustments."""
import numpy as np
from analyze import R, get, config, B, pairs, compare, json, math, defaultdict

def test(a,b):
    n,g,l=compare(a,b)
    assert n==len(a)==len(b)==200
    strata=defaultdict(list)
    for x,y in pairs(a,b):
        strata[x.level,x.domain].append(x.correct-y.correct)
    rng=np.random.default_rng(20261226)
    out=np.zeros(2000)
    for d in strata.values():
        out+=np.array(d)[rng.integers(0,len(d),(2000,len(d)))].sum(axis=1)
    p=sum(math.comb(g+l,j) for j in range(g,g+l+1))/2**(g+l)
    return (g-l)/2,np.percentile(out/2,[2.5,97.5]),p

for i,family in enumerate(json.loads((R/'validation.json').read_text())):
    ps={}
    for k,v in family.items():
        c=config(k)
        a=get(c,'sealed','8192' if i==2 else 'high')
        b=get(c if i==2 else B,'sealed')
        d,ci,p=test(a,b)
        assert math.isclose(d,v['diff_pp']) and math.isclose(p,v['p'])
        np.testing.assert_allclose(ci,v['ci'],atol=1e-10)
        ps[k]=p
    total=0
    for j,k in enumerate(sorted(ps,key=ps.get)):
        total=max(total,min(1,(len(ps)-j)*ps[k]))
        assert math.isclose(total,family[k]['adjusted_p'])
print('All 12 held-out comparisons verified.')
# Rebuild all 100 fixed-domain E2 tests, including p=1 for untriggered checks.
from analyze import read, score, fixed, rows, time
checks=read('confirm.csv')
raw={}
for c in fixed[1:]:
    code='K'+c[4:].replace('+','')
    for domain in range(1,11):
        ids={int(r['item']) for r in checks if r['stage']=='2x' and
             r['profile']==code and r['rule']=='E2' and int(r['domain'])==domain}
        raw[c,domain]=1.
        if not ids:
            continue
        def e2(profile):
            core=[x for x in get(profile) if x.level==0 and x.domain==domain]
            extra=[x for x in get(profile,'confirm') if x.stage=='2x' and x.item in ids]
            assert len(core)==40 and len(extra)==60
            return core+extra
        a,b=e2(B),e2(c)
        n,g,l=compare(a,b)
        assert n==100
        if (c,domain)==('Top-16+A',6):
            assert (score(a),score(b),g,l)==(91,75,18,2)
        raw[c,domain]=sum(math.comb(g+l,j) for j in range(g,g+l+1))/2**(g+l)
assert len(raw)==100 and min(raw,key=raw.get)==('Top-16+A',6)
p=min(raw.values())
print(f'E2 raw p = {p:.8f}. Smallest in 100 comparisons: Holm p = {100*p:.8f}.')

# Check every archived row against the trial-level responses.
for stage in ('2','3','23','4','5','4p'):
    index=defaultdict(list)
    for x in rows:
        if x.stage in (['2','3'] if stage=='23' else [stage]):
            for d in (0,x.domain):
                for l in (-1,x.level):
                    index[x.config,x.strategy,x.split,d,l].append(x)
    def subset(k,r,lev=-1):
        c,m=k.split('_')
        return index[config(c),m,r['split'],int(r['domain']),lev]
    for table in ('5.1','5.2','5.3'):
        tbl=read(f'matrices/tables-{stage}/{table}.csv')
        for r in tbl:
            if table=='5.2':
                a=subset(r['subject'],r)
                b=subset(r['reference'],r)
                n,g,l=compare(a,b)
                assert [n,g,l]==[int(r[k]) for k in ['pairs','gains','losses']]
                assert math.isclose(100*(g-l)/n,float(r['change_pp']),abs_tol=1e-6)
            else:
                a=subset(r['config'],r,int(r['difficulty']))
                assert (len(a),score(a))==(int(r['n']),int(r['correct']))
                if table=='5.3':
                    assert math.isclose(time(a),float(r['seconds']),abs_tol=1e-6)
                    assert sum(x.think>16384 for x in a)==int(r['very_long'])
print('Checked score counts, paired changes and timing totals across 18 matrices.')

