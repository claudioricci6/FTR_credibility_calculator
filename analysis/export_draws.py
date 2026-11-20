# (c) 2026 Claudio Ricci, University of Bologna. All rights reserved. See LICENSE.
import sys, numpy as np, pandas as pd, pymc as pm
d=pd.read_csv('data/dpca_ftr_panel.csv')
d['hospital']=d.hospital.replace({'Frisius MC, locatie Leeuwarden':'Medisch Centrum Leeuwarden'})
d=d[d.window.isin(['2021-2022','2023-2024'])].reset_index(drop=True)
h,hi=np.unique(d.hospital,return_inverse=True); w,wi=np.unique(d.window,return_inverse=True)
with pm.Model():
    mu=pm.Normal('mu',np.log(.1/.9),1.5); a=pm.ZeroSumNormal('a',sigma=0.5,shape=len(w))
    su=pm.HalfNormal('sigma_u',1.0); se=pm.HalfNormal('sigma_e',1.0)
    zu=pm.Normal('zu',0,1,shape=len(h)); ze=pm.Normal('ze',0,1,shape=len(d))
    pm.Binomial('y',n=d.major.values,p=pm.math.invlogit(mu+a[wi]+su*zu[hi]+se*ze),observed=d.deaths.values)
    tr=pm.sample(4000,tune=3000,chains=4,target_accept=0.99,random_seed=11,progressbar=False)
po=tr.posterior
df=pd.DataFrame({'mu':po.mu.values.ravel(),'sigma_u':po.sigma_u.values.ravel(),'sigma_e':po.sigma_e.values.ravel()})
df=df.sample(4000,random_state=1).reset_index(drop=True)
df.round(6).to_csv('data/posterior_draws_primary.csv',index=False)
print(df.describe().round(3))
