import openpyxl, csv, itertools

ELAN_EXPORT = "C:/Users/elisk/OneDrive/Desktop/A3/fullannotation.txt"   
GOLD_XLSX   = "C:/Users/elisk/OneDrive/Desktop/A3/GoldLabels.xlsx"  
OUT_CSV     = "C:/Users/elisk/OneDrive/Desktop/A3/results/turns_uptake.csv"

from scipy.stats import fisher_exact, mannwhitneyu
import numpy as np

T=[]
for l in open(ELAN_EXPORT,encoding='utf-8'):
    p=l.rstrip('\n').split('\t')
    if p[0] in('Speaker 1','Speaker 2') and len(p)>=15:
        T.append((p[1],float(p[3]),float(p[7]),p[-1]))
T.sort(key=lambda x:x[1])
ws=openpyxl.load_workbook(GOLD_XLSX,data_only=True)['Utterances']
U=[]
for r in range(5,69):
    U.append(dict(id=ws.cell(r,1).value,sp=ws.cell(r,2).value,b=ws.cell(r,3).value,da=ws.cell(r,10).value,rep=ws.cell(r,15).value,txt=ws.cell(r,4).value))
assert len(T)==len(U)
for t,u in zip(T,U):
    assert t[0]==u['sp'] and abs(t[1]-u['b'])<0.02,(t,u)
    u['e']=t[2];u['b']=t[1]
turns=[list(g) for k,g in itertools.groupby(U,key=lambda u:u['sp'])]
print(len(turns),'turns')
STRONG={'QUESTION','DIRECTIVE / REQUEST','REPAIR / CLARIFICATION'}
WEAK={'ACKNOWLEDGEMENT / BACKCHANNEL'}
rows=[]
for i,t in enumerate(turns[:-1]):
    nxt=turns[i+1][0]
    rep=any(u['rep'] in('REPETITION','REPLACEMENT','SEARCHING') for u in t)
    typ=[u['rep'] for u in t if u['rep'] in('REPETITION','REPLACEMENT','SEARCHING')]
    strong=nxt['da'] in STRONG or nxt['rep']=='MARKING'
    weak=nxt['da'] in WEAK
    gap=nxt['b']-t[-1]['e']
    rows.append(dict(turn=i+1,sp=t[0]['sp'],rep=rep,types='+'.join(typ),next_da=nxt['da'],next_rep=nxt['rep'],uptake=strong or weak,strong=strong,gap=round(gap,3),first=t[0]['id']))
w=csv.DictWriter(open(OUT_CSV,'w',newline=''),fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(len(rows),'turns with a following turn; repair',sum(r['rep'] for r in rows))
def tab(key):
    a=sum(1 for r in rows if r['rep'] and r[key]);b=sum(1 for r in rows if r['rep'] and not r[key])
    c=sum(1 for r in rows if not r['rep'] and r[key]);d=sum(1 for r in rows if not r['rep'] and not r[key])
    o,p=fisher_exact([[a,b],[c,d]],alternative='greater')
    print(key,[[a,b],[c,d]],'OR',round(o,2),'p',round(p,3),'rates',round(a/(a+b),2),round(c/(c+d),2))
tab('uptake');tab('strong')

for grp in ('SEARCHING',):
    rr=[r for r in rows if r['rep']]
    s=[r for r in rr if 'SEARCHING' in r['types']];o=[r for r in rr if 'SEARCHING' not in r['types']]
    t=[[sum(r['uptake'] for r in s),len(s)-sum(r['uptake'] for r in s)],[sum(r['uptake'] for r in o),len(o)-sum(r['uptake'] for r in o)]]
    print('H1b',t,fisher_exact(t,alternative='greater'))
gr=[r['gap'] for r in rows if r['rep']];gn=[r['gap'] for r in rows if not r['rep']]
print('gaps repair n',len(gr),'median',np.median(gr),'neg',sum(g<0 for g in gr));print('gaps non n',len(gn),'median',np.median(gn),'neg',sum(g<0 for g in gn))
u,p=mannwhitneyu(gr,gn,alternative='less');print('MWU',u,p)
print(sorted(gr));print(sorted(gn))
for r in rows:print(r)