# (c) 2026 Claudio Ricci, University of Bologna. All rights reserved. See LICENSE.
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, json, sys
out=sys.argv[1]; R=json.load(open(f'{out}/results_final.json')); c=R['pooled_major_rate']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#555','axes.linewidth':0.8,'xtick.color':'#333','ytick.color':'#333'})
BLUE='#2a6fb0'; GREY='#8a8a8a'
# Figure 1
cv=pd.read_csv(f'{out}/fig1_curve.csv'); ce=pd.read_csv(f'{out}/fig1_centres.csv')
fig,ax=plt.subplots(figsize=(6.3,4.2))
ax.fill_between(cv.K,cv.lo80,cv.hi80,color=BLUE,alpha=0.12,lw=0,label='80% credible interval')
ax.fill_between(cv.K,cv.lo50,cv.hi50,color=BLUE,alpha=0.22,lw=0,label='50% credible interval')
ax.plot(cv.K,cv.med,color=BLUE,lw=2,label='Posterior median')
for w,m in (('2021-2022','o'),('2023-2024','^')):
    s=ce[ce.window==w]; ax.scatter(s.major,s.rel_median,marker=m,s=34,facecolor='white',edgecolor='#222',lw=1,zorder=5,
                                   label=f'Dutch centres, {w.replace("-","–")}')
for y in (0.5,0.7): ax.axhline(y,color=GREY,lw=0.8,ls='--'); ax.text(598,y+0.012,f'R = {y}',ha='right',fontsize=8,color='#444')
ax.set_xlim(0,600); ax.set_ylim(0,1)
ax.set_xlabel('Patients with Clavien–Dindo grade ≥ III complication per centre (2-year period)')
ax.set_ylabel('Reliability of centre FTR')
sec=ax.secondary_xaxis('top',functions=(lambda k:k/(2*c),lambda v:v*2*c))
sec.set_xlabel('Equivalent annual resections (major complication rate 32.9%)',fontsize=8.5)
ax.legend(frameon=False,fontsize=7.5,loc='lower right',bbox_to_anchor=(1,0.08))
fig.tight_layout()
fig.savefig(f'{out}/Figure_1.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'}); fig.savefig(f'{out}/Figure_1.pdf')
fig.savefig(f'{out}/Figure_1_preview.png',dpi=150)
# Figure 2
it=pd.read_csv(f'{out}/fig2_italy.csv')
fig,ax=plt.subplots(figsize=(6.3,4.0))
ax.vlines(it.annual,it.rel_lo,it.rel_hi,color=BLUE,alpha=0.18,lw=0.8)
ax.scatter(it.annual,it.rel_med,s=10,color=BLUE,edgecolor='white',lw=0.4,zorder=4,label='Italian centres (posterior median, 80% CrI)')
for y in (0.5,0.7): ax.axhline(y,color=GREY,lw=0.8,ls='--'); ax.text(0.31,y+0.012,f'R = {y}',fontsize=8,color='#444')
ax.set_xscale('log'); ax.set_xlim(0.3,320); ax.set_ylim(0,1)
ax.set_xticks([0.33,1,3,10,30,100,300]); ax.set_xticklabels(['0.3','1','3','10','30','100','300'])
ax.set_xlabel('Annual pancreatic resections per centre (PNE 2022–2024, log scale)'); ax.set_ylabel('Projected reliability of centre FTR\n(3-year reporting period)')
ax.legend(frameon=False,fontsize=7.5,loc='upper left')
fig.tight_layout()
fig.savefig(f'{out}/Figure_2.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'}); fig.savefig(f'{out}/Figure_2.pdf')
fig.savefig(f'{out}/Figure_2_preview.png',dpi=150)
print(it.annual.max())
