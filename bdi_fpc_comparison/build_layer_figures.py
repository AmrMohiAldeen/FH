"""Plot recorded layer summaries; no codec or model execution."""
from pathlib import Path
import os,csv,textwrap
OUT=Path(__file__).resolve().parent
FIG=OUT/'layer_figures';FIG.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(FIG/'mpl_config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#263b4d','text.color':'#263b4d','axes.titleweight':'bold','figure.facecolor':'white'})
BLUE='#2875aa';GOLD='#d58a22';GRAY='#dbe2e8'
names={'cct':'CCT','convnextv2_nano':'ConvNeXtV2 Nano','mobilenet_v4':'MobileNetV4','googlenet':'GoogLeNet','inception_v3':'Inception v3'}
with (OUT/'bdi_fpc_comparison_layers.csv').open() as f:rows=list(csv.DictReader(f))
with (OUT.parent/'professor_report/tables/validated_layers.csv').open() as f:raw=list(csv.DictReader(f))
order={(r['model'],r['layer']):int(r['layer_index']) for r in raw if r['role']=='weights' and r['representation']=='int8' and r['policy']=='dynamic' and r['logical_bytes']=='64'}
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def subset(m,w=64):return [r for r in rows if r['model']==m and int(r['logical_bytes'])==w]
fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for ax,weighted,title in zip(axes,[False,True],['How many layers favor each codec?','How much source data is in those layers?']):
    left=np.zeros(len(names))
    for win,color in [('BDI',BLUE),('FPC',GOLD),('Tie',GRAY)]:
        vals=[]
        for m in names:
            r=subset(m);den=sum(int(x['source_bytes']) if weighted else 1 for x in r)
            vals.append(100*sum(int(x['source_bytes']) if weighted else 1 for x in r if x['smaller_output']==win)/den)
        ax.barh(list(names.values()),vals,left=left,color=color,label=win,height=.62)
        for i,v in enumerate(vals):
            if v>=8:ax.text(left[i]+v/2,i,f'{v:.0f}%',ha='center',va='center',color='white' if win!='Tie' else '#263b4d',fontsize=8)
        left+=vals
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Share (%)');ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
axes[0].legend(ncol=3,loc='lower left',bbox_to_anchor=(0,-.32),frameon=False)
save(fig,'overview')
for m in names:
    r=sorted(subset(m),key=lambda x:order[m,x['layer']])
    x=[order[m,v['layer']] for v in r]
    fig,ax=plt.subplots(figsize=(10,2.55),layout='constrained')
    for codec,color,marker in [('bdi',BLUE,'o'),('fpc',GOLD,'x')]:
        ax.plot(x,[float(v[codec+'_saved_percent']) for v in r],marker=marker,color=color,label=codec.upper(),markersize=4,lw=.7,alpha=.85)
    ax.axhline(0,color='#6c7882',ls='--',lw=.7);ax.set_ylim(-7,104);ax.set_xlabel('Recorded layer index (parameter registration order)');ax.set_ylabel('Layer saving (%)');ax.set_title('Every available layer at 64 B',fontsize=11);ax.legend(loc='upper right',ncol=2,frameon=True);ax.grid(alpha=.15)
    save(fig,m+'_all_layers')
    ranked=sorted(r,key=lambda v:abs(int(v['bdi_encoded_bytes'])-int(v['fpc_encoded_bytes'])),reverse=True)[:6]
    vals=[(int(v['bdi_encoded_bytes'])-int(v['fpc_encoded_bytes']))/1024 for v in ranked]
    labels=['\n'.join(textwrap.wrap(v['layer'],width=41,break_long_words=True,break_on_hyphens=False)) for v in ranked]
    fig,ax=plt.subplots(figsize=(10,2.85),layout='constrained')
    ax.barh(labels,vals,color=[GOLD if v>0 else BLUE for v in vals],height=.55);ax.invert_yaxis();ax.axvline(0,color='#6c7882',lw=.8)
    scale=max(abs(v) for v in vals);ax.set_xlim(min(0,min(vals))-scale*.28,max(0,max(vals))+scale*.30)
    for i,v in enumerate(vals):ax.text(v+scale*.02 if v>=0 else v-scale*.02,i,f'{v:+.3f}' if scale<1 else f'{v:+.1f}',ha='left' if v>=0 else 'right',va='center',fontsize=8)
    ax.set_xlabel('BDI bytes minus FPC bytes (KiB): negative = BDI smaller; positive = FPC smaller');ax.set_title('Six layers with the largest absolute codec byte difference',fontsize=11);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.tick_params(axis='y',labelsize=8)
    save(fig,m+'_difference')
fig,axes=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
for ax,m in zip(axes,['cct','mobilenet_v4']):
    for codec,color in [('bdi',BLUE),('fpc',GOLD)]:
        vals=[]
        for width in (64,128,256,512):
            r=subset(m,width);src=sum(int(v['source_bytes']) for v in r)
            vals.append(100*(1-sum(int(v[codec+'_encoded_bytes']) for v in r)/src))
        ax.plot([64,128,256,512],vals,'o-',color=color,label=codec.upper(),lw=1.5,markersize=4)
    ax.axhline(0,color='#6c7882',ls='--',lw=.8);ax.set_xticks([64,128,256,512]);ax.set_xlabel('Block width (bytes)');ax.set_ylabel('Byte-weighted layer saving (%)');ax.set_title(names[m],fontsize=11);ax.grid(alpha=.15);ax.legend(frameon=False)
save(fig,'width_effect')
print('Saved 12 layer figures, each as PNG and PDF.')
