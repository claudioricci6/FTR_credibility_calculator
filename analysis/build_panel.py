# (c) 2026 Claudio Ricci, University of Bologna. All rights reserved. See LICENSE.
import pandas as pd, numpy as np
out=[]
for y in [2022,2023,2024,2025]:
    d=pd.read_csv(f'data/dpca{y}.csv'); d['IndicatorNummer']=d.IndicatorNummer.astype(str)
    for loc,g in d.groupby('LocatieNaam'):
        g=g.set_index('IndicatorNummer')
        if g.loc['4','Indicator_nvt']==1 or pd.isna(g.loc['4','IndicatorWaarde']): continue
        N=g.loc['4','Noemer']; N5=g.loc['5','Noemer'] if not pd.isna(g.loc['5','Noemer']) else N
        comp=g.loc['4','Teller'] if not pd.isna(g.loc['4','Teller']) else round(g.loc['4','IndicatorWaarde']*N/100)
        dpct=g.loc['5','IndicatorWaarde']; deaths=g.loc['5','Teller'] if not pd.isna(g.loc['5','Teller']) else round(dpct*N/100)
        vol=g.loc['1','IndicatorWaarde'] if '1' in g.index else np.nan
        out.append(dict(window=f'{y-1}-{y}',hospital=loc,N=int(N),major=int(comp),deaths=int(deaths),
             death_pct_published=dpct,check=abs(deaths/N*100-dpct),PD_volume_year=vol))
df=pd.DataFrame(out); df['FTR']=df.deaths/df.major
df.to_csv('data/dpca_ftr_panel.csv',index=False)
print(df.check.max()); print(df.drop(columns='check').to_string())
print(df.groupby('window')[['N','major','deaths']].sum())
