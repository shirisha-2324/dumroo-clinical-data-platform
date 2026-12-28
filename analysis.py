import pandas as pd, numpy as np
from scipy import stats
c=pd.read_csv('output/conditions_clean.csv',parse_dates=['start_date'])
m=pd.read_csv('output/medications_clean.csv',parse_dates=['start_date','start_date'])
o=pd.read_csv('output/observations_clean.csv',parse_dates=['date'])
p=pd.read_csv('output/patients_clean.csv')
d=c[c.code.astype(str)=='44054006'].groupby('patient_id').start_date.min().rename('diab')
met=m[m.drug=='metformin'].groupby('patient_id').agg(met_start=('start_date','min'),met_stop=('start_date','max'))
co=pd.concat([d,met],axis=1,join='inner').reset_index()
h=o[o.code=='4548-4'][['patient_id','date','value']].dropna().sort_values('date')
x=co.merge(h,on='patient_id')
x=x[(x.date>=x.diab)&(x.date>=x.met_start)]
rows=[]
for pid,g in x.groupby('patient_id'):
    g=g.sort_values('date'); b=g.iloc[0]
    f=g[(g.date-b.date).dt.days.between(90,365)]
    if len(f)==0: continue
    f=f.iloc[(f.date-b.date).dt.days.sub(180).abs().argmin()]
    rows.append(dict(patient_id=pid,baseline_date=b.date,baseline_hba1c=b.value,followup_date=f.date,followup_hba1c=f.value,days=(f.date-b.date).days,change=f.value-b.value))
r=pd.DataFrame(rows).merge(p,on='patient_id',how='left')
print('eligible diabetes+metformin',len(co))
print('final cohort',len(r))
print(r[['baseline_hba1c','followup_hba1c','change','days']].describe())
t=stats.ttest_rel(r.followup_hba1c,r.baseline_hba1c)
print('mean change',r.change.mean(),'95% CI',stats.t.interval(0.95,len(r)-1,loc=r.change.mean(),scale=stats.sem(r.change)))
print('paired t-test p',t.pvalue)
print('improved >=0.5%',(r.change<=-0.5).mean())
r.to_csv('output/cohort.csv',index=False)
print(r.head())
