"""Plot two models from existing exact emitted-size histograms."""
from pathlib import Path
import csv,os
OUT=Path(__file__).resolve().parent
FIG=OUT/'capacity_figures';FIG.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'layer_figures/mpl_config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
rows=[]
for suffix in ('64_128','256_512'):
    with (OUT.parent/f'experiments_report_v2/tables/physical_capacity_histograms_{suffix}.csv').open() as f:
        rows.extend(r for r in csv.DictReader(f) if r['model'] in ('googlenet','inception_v3'))
with (OUT/'bdi_fpc_comparison_capacity_histograms.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for widths in ((64,128),(256,512)):
    fig,axes=plt.subplots(2,2,figsize=(10,7.1))
    fig.subplots_adjust(left=.085,right=.98,bottom=.09,top=.86,wspace=.22,hspace=.45)
    for i,(m,name) in enumerate([('googlenet','GoogLeNet'),('inception_v3','Inception v3')]):
        for j,b in enumerate(widths):
            ax=axes[i,j]
            for c,color in [('bdi','#2875aa'),('fpc','#d58a22')]:
                for fmt,ls in [('packed','-'),('framed','--'),('fallback',':')]:
                    r=sorted([x for x in rows if x['model']==m and x['logical_bytes']==str(b) and x['codec']==c and x['accounting']==fmt],key=lambda x:int(x['encoded_bytes']))
                    ax.step([0]+[int(x['encoded_bytes']) for x in r],[0]+[float(x['cdf_percent']) for x in r],where='post',color=color,ls=ls,lw=1.45,label=c.upper()+' / '+fmt)
            ax.set_title(f"{name} | B = {b} bytes\nn = {int(r[0]['total_complete_blocks']):,} complete blocks",fontsize=10)
            ax.set_xlim(0,b+max(9,b*.035));ax.set_ylim(0,102);ax.set_xticks([0,b/4,b/2,3*b/4,b]);ax.set_yticks([0,25,50,75,100]);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
            ax.axvline(b/2,color='#9ca6ad',lw=.7);ax.axvline(b,color='#7e8992',lw=.7)
            ax.set_xlabel('Capacity C: stored bytes per block');ax.set_ylabel('Blocks fitting in C (%)');ax.grid(axis='y',alpha=.22)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.99),fontsize=9)
    stem='cdf_'+'_'.join(map(str,widths))
    fig.savefig(FIG/(stem+'.png'),dpi=220);fig.savefig(FIG/(stem+'.pdf'));plt.close(fig)
print('Saved two CDF figures: two models, four block widths, 48 curves.')
