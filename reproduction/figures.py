"""Generate all SVG figures from the released numerical data."""
from analyze import (ROOT,R,S,allcfg,B,fixed,six,arms,pressure,routing,influence,
                     config,score,get,compare,json,mean)
from html import escape
from math import log
out=ROOT/'figures'
ink='#142f46'
muted='#445e70'
teal='#007769'
red='#ad4029'
blue='#295fb2'
light='#e8eef3'
def rect(x,y,w,h,c):
    buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def label(x,y,t,size=19,color=ink,weight=500,anchor='start'):
    buf.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>')
def dot(x,y,c,r=7):
    buf.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def start(i,title,note,h):
    global buf,path
    path=out/f'{i:02}.svg'
    buf=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {h}" width="1040" height="{h}" font-family="Arial, sans-serif"><title>{escape(title)}</title>']
    rect(0,0,1040,h,'#ffffff')
    rect(0,0,7,h,teal)
    label(34,39,'FIG  %02d'%i,18,teal,700)
    label(141,40,title,28,ink,700)
    label(34,75,note,19,muted)
    rect(34,91,970,2,light)
def end():
    path.write_text('\n'.join(buf+['</svg>'])+'\n',encoding='utf8')
def flow(i,title,note,boxes):
    start(i,title,note,231)
    for j,(a,b) in enumerate(boxes):
        x=34+j*248
        rect(x,112,225,96,light if j<3 else '#d7f1ea')
        label(x+12,149,a,22,ink,700)
        label(x+12,184,b,18,muted)
        if j<3 and i!=2:label(x+228,164,'›',30,teal)
    end()
flow(1,'One token at one MoE layer','Routed branch only. The shared expert is unchanged.',[
 ('Router','256 scores'),('Sort','Descending weight'),('Keep K','8 by default'),('Combine','Weighted outputs')])
flow(2,'Two decisions that affect different costs','The GPU cache is common to both policies. K controls the routed mixture.',[
 ('Fixed K','Same K per token'),('Dynamic K','8 to 16 per token'),('Weight cache','5,632 MiB on GPU'),('Execution','Prefill vs decode')])
flow(3,'Where would D7 stop?','Illustration. Earlier relative gaps are below 20%. This is not a measured trace.',[
 ('Rank 12','Weight 0.025'),('Rank 13','Weight 0.010'),('Drop','1 − 0.010 / 0.025'),('60% ≥ 20%','Keep 12')])
flow(4,'From discovery to a stress check','19 profiles entered. One withdrew after basic items. Counts per complete profile.',[
 ('Main / 18','1,000 + 200 retests'),('Budget / 6','(180 + 6) × 2'),('Held out / 6','200 items × 2'),('Pressure / 4','6 families × 3 sizes')])
def bars(i,title,note,data,lo,hi,fmt,zero=0):
    start(i,title,note,142+35*len(data))
    def pos(v):return 205+635*(v-lo)/(hi-lo)
    for v in sorted({lo,hi,zero}):
        label(pos(v),119,str(v),17,muted,500,'middle')
    for j,(c,v) in enumerate(data):
        y=144+j*35
        label(35,y+6,c,19,ink,700)
        rect(205,y-1,635,2,light)
        h=teal if v>=zero else red
        rect(min(pos(v),pos(zero)),y-5,abs(pos(v)-pos(zero)),10,h)
        dot(pos(v),y,h)
        label(998,y+6,fmt.format(v),19,h,700,'end')
    end()
plain=[c for c in fixed if '+' not in c]
bars(5,'Fixed K peaks at 12 in the main sample','Accuracy (%) on 1,000 items each. Origin is Top-8 at 86.4%.',[(c,S[c]['correct']/10) for c in plain],83,90,'{:.1f}%',86.4)
bars(6,'Mean reasoning length can explode at high K','Thinking tokens per main item, including failures. No Alpha.',[(c,S[c]['mean']) for c in plain],0,round(max(S[c]['mean'] for c in plain)/1000+.5)*1000,'{:,.0f}')
ds=[]
for c in plain[1:]:
    n,g,l=compare(get(c+'+A'),get(c))
    ds.append((c+(' *' if n==400 else ''),100*(g-l)/n))
bars(7,'Alpha vs the same K without calibration','Paired difference in percentage points. * Top-16 uses only 400 basic items. All others use 1,000.',ds,-7,0,'{:+.2f} pp')
def textcolor(color):
    rgb=[int(color[q:q+2],16)/255 for q in (1,3,5)]
    lum=sum(w*(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)
            for w,v in zip((.2126,.7152,.0722),rgb))
    return '#ffffff' if lum<.179 else '#000000'
def grid(i,title,note,cols,data,signed=False):
    start(i,title,note,145+33*len(data))
    w=856/len(cols)
    for j,k in enumerate(cols):
        label(146+(j+.5)*w,121,k,18,muted,700,'middle')
    for r,(c,vals) in enumerate(data):
        y=129+r*33
        label(34,y+22,c,18,ink,700)
        for j,v in enumerate(vals):
            x=146+j*w
            hue=teal if v>=0 else red
            base=signed and r==0
            a=v/310 if i==18 else v/max(d[j] for _,d in data) if i==12 else min(1,abs(v)/8 if signed else v/65 if i==8 else max(0,(v-55)/45))
            color=light if base else '#'+''.join('%02x'%round(247*(1-a)+a*int(hue[q:q+2],16)) for q in (1,3,5))
            rect(x,y,w-2,31,color)
            val=(f'{v:.1f}' if i==8 else f'{v:+g}' if signed and not base else f'{v:g}')
            label(x+w/2,y+22,val,18,textcolor(color),600,'middle')
    end()
grid(8,'Observed decode K, by policy','Percent of routed layer events, repeats included. Rows sum to 100% before rounding.',list(range(8,17)),
     [(d['config'],[d[f'k{j}'] for j in range(8,17)]) for d in routing if d['phase']=='decode'])
def domains(c,cols):return [1000*S[c]['C'+str(i)]/S[c]['n'] for i in cols]
grid(9,'Accuracy across ten domains','Main items (%). * Basic tier only, 40 items per domain vs 100 for other rows. Color scale starts at 55%.',
     ['C'+str(k) for k in range(1,11)],[(c+('*' if S[c]['n']==400 else ''),domains(c,range(1,11))) for c in allcfg])
cols=[2,4,8,9,1,3,7,10,5,6]
grid(10,'Agent tasks: gains and losses vs Top-8','Gray row = baseline %. Other rows = percentage points. Core (4), work (4), external knowledge (2).',
    ['C'+str(k) for k in cols],[(c,[x-(y if c!=B else 0) for x,y in zip(domains(c,cols),domains(B,cols))]) for c in [B,'Top-10','Top-12','Top-16','D1','D2','D3','D7']],True)
start(11,'Accuracy and time per correct answer','18 profiles. Accuracy (%) vs seconds per correct (log). Teal = non-dominated points.',447)
def X(v):return 93+866*log(v/5)/log(11)
def Y(v):return 382-34*(v-82)
for y in range(82,91,2):
    rect(93,Y(y),865,1,light)
    label(42,Y(y)+6,y)
for x in (5,7,10,15,20,30,40,50):
    rect(X(x),110,1,280,light)
    label(X(x),419,x,18,muted,500,'middle')
for c,v in S.items():
    if v['n']!=1000:continue
    x=X(v['sec_ok']);y=Y(v['correct']/10)
    assert x<1000
    dot(x,y,teal if c in ('Top-12','D7','Top-12+A','Top-10') else muted,6)
    offsets={B:(-63,6),'Top-10':(-40,-13),'Top-12+A':(-28,46),'Top-12':(-45,-14),'D7':(-13,-14),'Top-20':(6,-14),'Top-24':(6,-14)}
    if c in offsets:
        dx,dy=offsets[c]
        label(x+dx,y+dy,c,17,ink,700)
end()
grid(12,'Reasoning length: median and upper tail','Thinking tokens by percentile, rounded. Darker shading emphasizes larger values within each column.',
    ['Median','P95','P99'],[(c,[round(S[c][k]) for k in ('p50','p95','p99')]) for c in six])
v=influence()[0]
bars(13,'Four prompts account for most of the time saved','Exploratory subset with at least one natural run above 16,384 thinking tokens. Six profiles per item.',[
    ('Item share',400/180),('High time',v['high_s']/sum(x['high_s'] for x in influence())*100),('Net saving',v['saving_share'])],0,100,'{:.1f}%')
for i,k in enumerate(['score','time'],14):
    bars(i,'Change in correct answers' if i==14 else 'Reduction in total response time',
         '8,192 budget vs natural high on the same 180 items per configuration. Historical cases excluded.',
         [(d['config'],d['cap']-d['high'] if i==14 else 100*(1-d['cap_s']/d['high_s'])) for d in arms[:6]],
         -2 if i==14 else 0,2 if i==14 else 65,'{:+d}' if i==14 else '{:.1f}%')
grid(16,'Main and held-out accuracy','Different item sets. Natural high only. Each column shows accuracy (%).',['Main (1,000)','Held out (200)'],
     [(c,[S[c]['correct']/10,score(get(c,'sealed'))/2]) for c in six])
start(17,'Held-out effects vs Top-8','Natural high. Differences in pp with pointwise 95% paired bootstrap intervals. D7 was primary.',354)
def axis(v):return 475+32*v
for v in range(-10,9,2):
    label(axis(v),122,v,18,muted,500,'middle')
    rect(axis(v),130,1,207,muted if v==0 else light)
for j,(k,d) in enumerate(json.loads((R/'validation.json').read_text())[1].items()):
    y=152+j*41
    l,u=d['ci']
    label(34,y+6,config(k),19,ink,700)
    rect(axis(l),y-2,axis(u)-axis(l),4,teal)
    dot(axis(d['diff_pp']),y,teal)
    label(998,y+6,f"{d['diff_pp']:+.1f} [{l:.4g}, {u:.1f}]",18,ink,600,'end')
end()
grid(18,'Long inputs dominate response time','Mean seconds per response (six per cell). Shared scale 0–310 s. 1K = 1,024 input tokens.',['1K','128K','252K'],
     [(c,[round(x['seconds'],1) for x in pressure if x['config']==c]) for c in [B,'Top-12','Top-16','D2']])
print('Wrote 18 figures.')
