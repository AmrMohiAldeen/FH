"""Build the professor report from saved empirical summaries. Use --refresh to audit sources."""
from pathlib import Path
import argparse, base64, html, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
FIG=OUT/'figures'
REPS=['fp32','int16','int8']; WIDTHS=[32,64,128]; CODECS=['bdi','fpc']
ROLES=['weights','activation_output']
COLORS={'fp32':'#355f89','int16':'#b07735','int8':'#43806b','bdi':'#355f89','fpc':'#b07735'}
NAMES={'cct':'CCT','convnextv2_nano':'ConvNeXtV2 Nano','densenet121':'DenseNet121','googlenet':'GoogLeNet','inception_v3':'Inception v3','mobilenet_v2':'MobileNetV2','mobilenet_v4':'MobileNetV4','resnet18':'ResNet18','vgg16_bn':'VGG16-BN'}
RNAME={'weights':'Weights','activation_output':'Output activations','activation_input':'Input activations'}
BINCOL=['#355f89','#6295b9','#9ab7c4','#d8dfde','#a1a1a1','#ad5e51']
BINLAB=['0 < s ≤ B/4','B/4 < s ≤ B/2','B/2 < s ≤ 3B/4','3B/4 < s < B','s = B','s > B']
plt.rcParams.update({'font.family':['Arial','DejaVu Sans','sans-serif'],'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'grid.linewidth':.5,'grid.color':'#e1e1e1','svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})

def table(name):return pd.read_csv(OUT/'tables'/f'{name}.csv',keep_default_na=False)
def sub(d,**kw):
    for k,v in kw.items():d=d[d[k]==v]
    return d
def row(d,**kw):return sub(d,**kw).iloc[0]
def fmt(n):return f'{int(n):,}'
def count(n):return f'n={n/1e6:.2f}M' if n>=1e6 else f'n={int(n):,}'
def axes_style(ax,percent=True):
    ax.set_axisbelow(True);ax.grid(axis='y')
    if percent:ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_ylim(0,102)
def savefig(fig,name):
    FIG.mkdir(exist_ok=True)
    for ext in ['svg','pdf','png']:
        fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)
    print('Exported',name,flush=True)
    return name
def legend_rep(fig):
    handles=[Line2D([0],[0],color=COLORS[r],lw=1.8,label=r.upper()) for r in REPS]
    handles += [Line2D([0],[0],color='#333',lw=1.8,ls=ls,label=c.upper()) for c,ls in [('bdi','-'),('fpc','--')]]
    fig.legend(handles=handles,loc='outside upper center',ncol=5,frameon=False)

def histogram(over,h):
    fig,axs=plt.subplots(2,3,figsize=(12,6.0),layout='constrained')
    labels=['1–8','9–16','17–24','25–32','33–40','41–48','49–56','57–63','64','>64']
    for i,role in enumerate(ROLES):
        for j,r in enumerate(REPS):
            ax=axs[i,j]
            for n,c in enumerate(CODECS):
                g=sub(h,role=role,representation=r,block_size=64,codec=c).groupby('returned_bytes').block_count.sum()
                x=g.index.to_numpy();w=g.to_numpy();mask=[(x>=a)&(x<=b) for a,b in [(1,8),(9,16),(17,24),(25,32),(33,40),(41,48),(49,56),(57,63),(64,64),(65,999)]]
                bars=[100*w[m].sum()/w.sum() for m in mask]
                ax.bar(np.arange(10)+(n-.5)*.37,bars,.36,color=COLORS[c],label=c.upper())
            N=row(over,role=role,representation=r,block_size=64,codec='bdi').blocks
            ax.set_title(f'{RNAME[role]} · {r.upper()}\n{count(N)} per codec',pad=8)
            ax.set_xticks(range(10),labels,rotation=45,ha='right');axes_style(ax)
            ax.axvspan(7.5,8.5,color='#eee',zorder=-1);ax.axvline(8.5,color='#555',ls=':',lw=.7)
            if j==0:ax.set_ylabel('Blocks (%)')
            if i==1:ax.set_xlabel('Estimated returned size (byte bins)')
    fig.legend(handles=[Patch(color=COLORS[c],label=c.upper()) for c in CODECS],loc='outside upper center',ncol=2,frameon=False)
    return savefig(fig,'01_size_histograms')

def cdfs(cdf,models=None,role=None,name='02_empirical_cdfs'):
    if models is None:
        fig,axs=plt.subplots(2,3,figsize=(12,6.1),layout='constrained')
        panels=[(axs[i,j],ro,None,b) for i,ro in enumerate(ROLES) for j,b in enumerate(WIDTHS)]
    else:
        fig,axs=plt.subplots(3,3,figsize=(12,9.0),layout='constrained')
        panels=[(ax,role,m,64) for ax,m in zip(axs.flat,models)]
    for ax,ro,m,b in panels:
        for r in REPS:
            for c in CODECS:
                if m is None:
                    g=sub(cdf,role=ro,representation=r,block_size=b,codec=c)
                    x=g.capacity_bytes.to_numpy(); y=g.block_weighted_percent.to_numpy()
                else:
                    g=sub(cdf,role=ro,model=m,representation=r,block_size=b,codec=c).groupby('returned_bytes').block_count.sum().sort_index()
                    x=np.r_[0,g.index.to_numpy()];y=np.r_[0,100*g.cumsum().to_numpy()/g.sum()]
                ax.step(np.r_[x,b*1.07],np.r_[y,100],where='post',color=COLORS[r],ls='-' if c=='bdi' else '--',lw=1.5)
        for p in (50,95):ax.axhline(p,color='#bbb',ls=':',lw=.6)
        ax.axvline(b,color='#333',ls=':',lw=.8);ax.text(b,4,' B',fontsize=7)
        ax.set_title(f'{RNAME[ro]} · B={b} B' if m is None else NAMES[m]);axes_style(ax)
        ax.set_xlim(0,b*1.07);ax.set_xticks([0,b/4,b/2,3*b/4,b])
        ax.set_xlabel('Estimated storage capacity (B)');ax.set_ylabel('Blocks that fit (%)')
    legend_rep(fig)
    return savefig(fig,name)

def model_bars(models):
    fig,axs=plt.subplots(2,2,figsize=(12,8.0),layout='constrained')
    names=list(NAMES)
    for i,ro in enumerate(ROLES):
        for j,r in enumerate(['int16','int8']):
            ax=axs[i,j];N=0
            for mi,m in enumerate(names):
                for ci,c in enumerate(CODECS):
                    g=row(models,role=ro,model=m,representation=r,block_size=64,codec=c)
                    y=mi*2.6+ci;left=0
                    for n,color in enumerate(BINCOL):
                        value=g[f'bin_{n+1}'];ax.barh(y,value,left=left,height=.8,color=color,linewidth=.1,edgecolor='white');left+=value
                    ax.text(101,y,'B' if c=='bdi' else 'F',fontsize=7,va='center')
                N+=g.blocks
            ax.set_yticks(np.arange(9)*2.6+.5,[NAMES[m] for m in names]);ax.invert_yaxis()
            ax.set_title(f'{RNAME[ro]} · {r.upper()} · B=64 B\n{count(N)} per codec')
            ax.set_xlim(0,104);ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_xlabel('Blocks in each size category (%)');ax.grid(axis='x',alpha=.5);ax.set_axisbelow(True)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(BINCOL,BINLAB)],loc='outside upper center',ncol=3,frameon=False)
    return savefig(fig,'04_model_size_categories')

def representation(over):
    fig,axs=plt.subplots(2,3,figsize=(12,5.8),layout='constrained')
    for i,ro in enumerate(ROLES):
        for j,r in enumerate(REPS):
            ax=axs[i,j]
            for c in CODECS:
                g=sub(over,role=ro,representation=r,codec=c).sort_values('block_size');x=g.block_size.to_numpy()
                for threshold,mk in [(25,'s'),(50,'o'),(75,'^')]:
                    ax.plot(x,g[f'fit_{threshold}'],color=COLORS[c],ls='-' if c=='bdi' else '--',marker=mk,ms=4,lw=1.3,alpha=1 if threshold==50 else .75)
            ax.set_title(f'{RNAME[ro]} · {r.upper()}');ax.set_xticks(WIDTHS);ax.set_xlim(25,137);ax.set_ylim(0,60);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.grid(axis='y');ax.set_xlabel('Logical block size B (bytes)')
            if j==0:ax.set_ylabel('Blocks fitting relative capacity (%)')
    handles=[Line2D([0],[0],color=COLORS[c],ls='-' if c=='bdi' else '--',label=c.upper()) for c in CODECS]+[Line2D([0],[0],color='#333',marker=m,ls='',label=l) for m,l in [('s','capacity B/4'),('o','capacity B/2'),('^','capacity 3B/4')]]
    fig.legend(handles=handles,loc='outside upper center',ncol=5,frameon=False)
    return savefig(fig,'03_granularity_percentiles')

def layers(layer):
    fig,axs=plt.subplots(2,2,figsize=(12,9.1),layout='constrained')
    select=[]
    for i,m in enumerate(['resnet18','inception_v3']):
        for j,ro in enumerate(ROLES):
            ax=axs[i,j]
            base=sub(layer,model=m,role=ro,representation='int8',block_size=64,codec='bdi').sort_values('order')
            ix=np.unique(np.r_[0,np.rint(np.linspace(0,len(base)-1,14)).astype(int),len(base)-1]);chosen=base.iloc[ix]
            labels=[]
            for n,(_,z) in enumerate(chosen.iterrows()):
                name=z.layer.removesuffix('.weight');labels.append(f'{int(z.order):03} {name} [{z.module_type}]')
                for ci,c in enumerate(CODECS):
                    q=row(layer,model=m,role=ro,representation='int8',block_size=64,codec=c,layer=z.layer)
                    y=n+(ci-.5)*.25
                    ax.plot([q.p50,q['max']],[y,y],color=COLORS[c],lw=1,alpha=.6)
                    for col,mk in [('p50','o'),('p95','^'),('p99','s'),('max','|')]:ax.plot(q[col],y,mk,color=COLORS[c],ms=4)
                    ax.text(67,y,f'{q.fit_50:.0f}%',fontsize=6.6,va='center',color=COLORS[c])
                    select.append(q.to_dict())
            ax.set_yticks(range(len(labels)),labels,fontsize=7.1);ax.invert_yaxis();ax.set_xlim(0,79);ax.set_xticks([0,16,32,48,64]);ax.axvline(64,color='#333',lw=.7,ls=':');ax.grid(axis='x');ax.set_xlabel('Estimated size (B)      right: fit ≤32 B')
            ax.set_title(f'{NAMES[m]} · {RNAME[ro]} · INT8\n{len(chosen)} / {len(base)} recorded locations')
    handles=[Line2D([0],[0],color=COLORS[c],label=c.upper()) for c in CODECS]+[Line2D([0],[0],color='#333',marker=m,ls='',label=l) for m,l in [('o','P50'),('^','P95'),('s','P99'),('|','MAX')]]
    fig.legend(handles=handles,loc='outside upper center',ncol=6,frameon=False)
    pd.DataFrame(select).to_csv(OUT/'tables/figure05_selected_layers.csv',index=False)
    return savefig(fig,'05_layer_percentiles')

def codec_wins(wins):
    fig,axs=plt.subplots(2,3,figsize=(12,6.6),layout='constrained');names=list(NAMES)
    for i,ro in enumerate(ROLES):
        for j,r in enumerate(REPS):
            ax=axs[i,j]
            for mi,m in enumerate(names):
                g=row(wins,role=ro,model=m,representation=r,block_size=64);left=0
                for col,color in [('bdi_smaller_percent',COLORS['bdi']),('tie_percent','#d0d0d0'),('fpc_smaller_percent',COLORS['fpc'])]:
                    v=g[col];ax.barh(mi,v,left=left,color=color,height=.72);left+=v
            ax.set_yticks(range(9),[NAMES[m] for m in names] if j==0 else ['']*9);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_title(f'{RNAME[ro]} · {r.upper()}');ax.set_xlabel('Matched blocks (%)');ax.set_axisbelow(True);ax.grid(axis='x')
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [(COLORS['bdi'],'BDI smaller'),('#d0d0d0','Equal size'),(COLORS['fpc'],'FPC smaller')]],loc='outside upper center',ncol=3,frameon=False)
    return savefig(fig,'06_paired_codec_wins')

def tails(over):
    fig,axs=plt.subplots(2,2,figsize=(12,7.2),layout='constrained')
    for i,ro in enumerate(ROLES):
        for j,c in enumerate(CODECS):
            ax=axs[i,j];data=[];labs=[]
            for r in REPS:
                for b in WIDTHS:
                    q=row(over,role=ro,representation=r,block_size=b,codec=c)
                    data.append([q.p50,q.p90,q.p95,q.p99,q['max']]);labs.append(f'{r.upper()} / {b} B')
            arr=np.array(data);norm=arr/np.tile(WIDTHS,3)[:,None]
            ax.imshow(norm,vmin=0,vmax=1,cmap='Blues',aspect='auto')
            for y in range(9):
                for x in range(5):ax.text(x,y,str(arr[y,x]),ha='center',va='center',color='white' if norm[y,x]>.65 else '#222',fontsize=9)
            ax.set_yticks(range(9),labs);ax.set_xticks(range(5),['P50','P90','P95','P99','MAX']);ax.set_title(f'{RNAME[ro]} · {c.upper()}');ax.set_xlabel('Cell value = estimated bytes; shade = size / B')
    return savefig(fig,'07_capacity_and_tail_sizes')

def sparsity(layer,models):
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,c in zip(axs[:2],CODECS):
        for ro,mk,color in [('weights','o','#355f89'),('activation_output','x','#b07735')]:
            g=sub(layer,role=ro,representation='int8',block_size=64,codec=c)
            ax.scatter(100*g.representation_zero_fraction,g.fit_50,s=9,marker=mk,c=color,alpha=.35,rasterized=True,label=f'{RNAME[ro]} ({len(g):,})')
        ax.set_title(f'{c.upper()} · all recorded layers/modules');ax.set_xlabel('Zero-valued elements (%)');ax.set_ylabel('Blocks fitting ≤32 B (%)');axes_style(ax);ax.set_xlim(-2,102);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.legend(loc='upper left',fontsize=7,frameon=False)
    ax=axs[2]
    for ro,c in [('weights','#355f89'),('activation_output','#b07735')]:
        g=sub(models,role=ro,representation='int8',block_size=64,codec='bdi')
        ax.scatter(100*g.representation_zero_fraction,g.fit_50,color=c,s=24,label=RNAME[ro])
        for _,q in g[g.model.isin(['inception_v3','googlenet','convnextv2_nano'])].iterrows():
            if q.model=='convnextv2_nano':
                ax.annotate('ConvNeXt '+('weights' if ro=='weights' else 'outputs'),(100*q.representation_zero_fraction,q.fit_50),xytext=(8,20 if ro=='weights' else 10),textcoords='data',fontsize=6.8,arrowprops={'arrowstyle':'-','color':'#777','lw':.5})
            else:ax.annotate(NAMES[q.model],(100*q.representation_zero_fraction,q.fit_50),xytext=(2,4),textcoords='offset points',fontsize=6.8)
    ax.set_title('BDI · model distributions');ax.set_xlabel('Zero-valued elements (%)');ax.set_ylabel('Blocks fitting ≤32 B (%)');axes_style(ax);ax.set_xlim(-2,108);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    return savefig(fig,'08_sparsity_and_role_comparison')

def concentration(layer):
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained');rows=[]
    for ax,ro in zip(axs,ROLES):
        for m in NAMES:
            g=sub(layer,role=ro,model=m,representation='int8',block_size=64,codec='bdi').copy()
            g['raw_blocks']=np.rint(g.blocks*g.raw_percent/100).astype('int64');g=g.sort_values(['raw_blocks','layer'],ascending=[False,True]);N=g.raw_blocks.sum()
            if not N:continue
            x=100*np.arange(1,len(g)+1)/len(g);y=100*g.raw_blocks.cumsum().to_numpy()/N
            ax.plot(np.r_[0,x],np.r_[0,y],lw=1.4,label=NAMES[m])
            for rank,(_,q) in enumerate(g.iterrows(),1):rows.append({'role':ro,'model':m,'rank':rank,'layer':q.layer,'raw_blocks':q.raw_blocks,'share_percent':100*q.raw_blocks/N,'cumulative_percent':y[rank-1],'total_layers':len(g),'total_raw_blocks':N})
        ax.plot([0,100],[0,100],color='#999',ls=':',lw=.7);ax.set_title(f'{RNAME[ro]} · INT8 BDI · B=64 B');axes_style(ax);ax.set_xlim(0,100);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_xlabel('Layers/modules ranked by raw-block count (%)');ax.set_ylabel('Cumulative raw-size blocks (%)')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=5,frameon=False,fontsize=7.8)
    pd.DataFrame(rows).to_csv(OUT/'tables/raw_block_concentration.csv',index=False)
    return savefig(fig,'09_raw_block_concentration')

def balanced(cdf):
    fig,axs=plt.subplots(1,2,figsize=(12,3.8),layout='constrained')
    for ax,ro in zip(axs,ROLES):
        for c in CODECS:
            g=sub(cdf,role=ro,representation='int8',block_size=64,codec=c)
            for basis,ls in [('block_weighted_percent','-'),('model_balanced_percent','--')]:ax.step(g.capacity_bytes,g[basis],where='post',color=COLORS[c],ls=ls,lw=1.8)
        ax.set_title(f'{RNAME[ro]} · INT8 · B=64 B');axes_style(ax);ax.set_xlim(0,68);ax.set_xlabel('Estimated capacity (B)');ax.set_ylabel('Blocks that fit (%)');ax.axvline(64,color='#333',ls=':',lw=.6)
    handles=[Line2D([0],[0],color=COLORS[c],label=c.upper()) for c in CODECS]+[Line2D([0],[0],color='#333',ls=ls,label=l) for ls,l in [('-','Block weighted'),('--','Equal model weight')]]
    fig.legend(handles=handles,loc='outside upper center',ncol=4,frameon=False)
    return savefig(fig,'S01_aggregation_sensitivity')

def mode_plot(modes):
    fig,axs=plt.subplots(2,2,figsize=(12,6.9),layout='constrained')
    for i,ro in enumerate(ROLES):
        for j,c in enumerate(CODECS):
            ax=axs[i,j];d=sub(modes,role=ro,representation='int8',block_size=64,codec=c)
            p=d.pivot(index='model',columns='category',values='count').reindex(list(NAMES)).fillna(0)
            p=p.div(p.sum(axis=1),axis=0)*100
            ax.imshow(p.to_numpy(),cmap='Blues',vmin=0,vmax=100,aspect='auto')
            for y in range(len(p)):
                for x in range(len(p.columns)):
                    v=p.iloc[y,x];ax.text(x,y,f'{v:.0f}',ha='center',va='center',fontsize=6.8,color='white' if v>65 else '#222')
            labs=[x.replace('base','b').replace('_delta','d').replace('repeat_','rep') for x in p.columns]
            ax.set_xticks(range(len(labs)),labs,rotation=35,ha='right');ax.set_yticks(range(9),[NAMES[m] for m in p.index]);ax.set_title(f'{RNAME[ro]} · {c.upper()}\npercent of '+('blocks' if c=='bdi' else '32-bit source words'))
    return savefig(fig,'S04_codec_category_frequency')

def sample_plot(samples):
    fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout='constrained');names=list(NAMES)
    for ax,c in zip(axs,CODECS):
        arrays=[sub(samples,model=m,representation='int8',codec=c).saving_percent.to_numpy() for m in names]
        ax.boxplot(arrays,orientation='horizontal',whis=(0,100),showfliers=False,tick_labels=[NAMES[m] for m in names],patch_artist=True,boxprops={'facecolor':COLORS[c],'alpha':.35},medianprops={'color':'#222'})
        ax.set_title(f'{c.upper()} · output activations · INT8 · B=64 B');ax.invert_yaxis();ax.set_xlabel('Estimated byte saving per input (%)');ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.grid(axis='x');ax.set_xlim(-1,65)
    return savefig(fig,'S05_activation_input_variability')

def smoke_plot(smoke):
    fig,axs=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for i,ro in enumerate(['weights','activation_output']):
        for j,r in enumerate(REPS):
            ax=axs[i,j];d=sub(smoke,data_role=ro,representation=r,logical_block_bytes=64,is_tail=False)
            assert len(d)>0, f'Missing smoke population: {ro}, {r}'
            for c in CODECS:
                g=sub(d,codec=c)
                assert len(g)>0, f'Missing smoke codec: {ro}, {r}, {c}'
                for col,ls in [('canonical_codec_bytes','-'),('serialized_stream_bytes','--')]:
                    v=g.groupby(col).size().sort_index();ax.step(np.r_[0,v.index.to_numpy(),75],np.r_[0,100*v.cumsum().to_numpy()/v.sum(),100],where='post',color=COLORS[c],ls=ls,lw=1.6)
            ax.set_title(f'{RNAME[ro]} · {r.upper()}\n{count(len(d)//2)} per codec');axes_style(ax);ax.set_xlim(0,75);ax.axvline(64,color='#333',ls=':',lw=.8);ax.set_xlabel('Encoded physical bytes (capacity)');ax.set_ylabel('Blocks that fit (%)')
    fig.legend(handles=[Line2D([0],[0],color=COLORS[c],label=c.upper()) for c in CODECS]+[Line2D([0],[0],color='#333',ls=ls,label=l) for ls,l in [('-','Canonical (metadata included)'),('--','Serialized (F1/B1 wrapper included)')]],loc='outside upper center',ncol=4,frameon=False)
    return savefig(fig,'S06_smoke_encoded_accounting')

def display_table(d,cols,caption):
    e=d[[x for x,_ in cols]].copy()
    for c in e:
        if c=='role':e[c]=e[c].map(RNAME)
        elif c=='model':e[c]=e[c].map(NAMES)
        elif c in ['representation','codec']:e[c]=e[c].str.upper()
        elif c in ['blocks','valid_bytes','padded_bytes','padding_bytes','estimated_bytes']:e[c]=e[c].map(fmt)
        elif pd.api.types.is_numeric_dtype(e[c]):e[c]=e[c].map(lambda x:f'{x:.2f}' if not float(x).is_integer() else str(int(x)))
    e.columns=[l for _,l in cols]
    return '<div class="table-wrap">'+e.to_html(index=False,escape=True,border=0,classes='data')+f'</div><p class="table-caption">{caption}</p>'

def figure(number,name,title,caption,source):
    svg=base64.b64encode((FIG/f'{name}.svg').read_bytes()).decode()
    return f'<figure id="fig-{number}"><h3>Figure {number}. {title}</h3><img src="data:image/svg+xml;base64,{svg}" alt="{html.escape(title)}"><figcaption><strong>Figure {number}.</strong> {caption}<span class="source">Data: {source}. <a href="figures/{name}.svg">SVG</a> · <a href="figures/{name}.pdf">PDF</a> · <a href="figures/{name}.png">300 dpi PNG</a></span></figcaption></figure>'

def render(over,models,layer,cdf,wins,samples,smoke,files):
    validation=json.loads((OUT/'validation.json').read_text());manifest=json.loads((ROOT/'Results/bdi_fpc/manifest.json').read_text())
    def ov(ro,r,c,b=64):return row(over,role=ro,representation=r,codec=c,block_size=b)
    def mod(ro,m,r,c):return row(models,role=ro,model=m,representation=r,codec=c,block_size=64)
    q=ov('weights','int8','bdi');a=ov('activation_output','int8','bdi')
    balw=row(cdf,role='weights',representation='int8',codec='bdi',block_size=64,capacity_bytes=32)
    bala=row(cdf,role='activation_output',representation='int8',codec='bdi',block_size=64,capacity_bytes=32)
    setup=[]
    for m in NAMES:
        w=mod('weights',m,'fp32','bdi');aa=mod('activation_output',m,'fp32','bdi')
        setup.append({'model':m,'weight_tensors':len(sub(layer,model=m,role='weights',representation='fp32',block_size=64,codec='bdi')),'output_modules':len(sub(layer,model=m,role='activation_output',representation='fp32',block_size=64,codec='bdi')),'weight_bytes':w.valid_bytes,'output_bytes':aa.valid_bytes,'weight_blocks':w.blocks,'output_blocks':aa.blocks})
    setup=pd.DataFrame(setup);setup.to_csv(OUT/'tables/experimental_population.csv',index=False)
    columns=[('role','Population'),('representation','Rep.'),('codec','Codec'),('blocks','Blocks'),('fit_25','≤16 B (%)'),('fit_50','≤32 B (%)'),('fit_75','≤48 B (%)'),('raw_percent','=64 B (%)'),('p50','P50 B'),('p90','P90 B'),('p95','P95 B'),('p99','P99 B'),('max','MAX B')]
    capacities=sub(over,block_size=64);capacities=capacities[capacities.role.isin(ROLES)]
    # Final storage per represented element explicitly separates quantization and codec effects.
    per_element=[]
    for ro in ROLES:
        for r,width in [('fp32',4),('int16',2),('int8',1)]:
            for c in CODECS:
                d=sub(models,role=ro,representation=r,block_size=64,codec=c)
                e=d.estimated_bytes.sum()/d.element_count.sum()
                per_element.append({'role':ro,'representation':r,'codec':c,'representation_B_per_element':width,'encoded_B_per_element':e,'percent_FP32':100*e/4,'lossless_saving_percent':100*(1-d.estimated_bytes.sum()/d.valid_bytes.sum()),'padding_bytes':d.padding_bytes.sum()})
    per_element=pd.DataFrame(per_element);per_element.to_csv(OUT/'tables/quantization_vs_codec.csv',index=False)
    def f(n,title,cap,source):return figure(str(n),files[n],title,cap,source)
    parts=[]
    parts.append(f'''<header><p class="eyebrow">DNN MEMORY COMPRESSION · EMPIRICAL RESULTS</p><h1>Distributions of compressed<br>neural-network memory blocks</h1><p class="subtitle">Nine CIFAR-10 models · FP32, INT16 and INT8 · 32, 64 and 128-byte logical blocks · BDI and FPC</p><p class="date">Report prepared 13 October 2026 · Full study completed 21 September 2026</p></header>
    <div class="abstract"><strong>Research focus.</strong> How much storage does a block need, and where do difficult blocks occur? At 64 B, INT8 BDI fits {q.fit_50:.1f}% of weight blocks and {a.fit_50:.1f}% of output-activation blocks in 32 B under the recorded estimator accounting. Giving each model equal weight changes these fractions to {balw.model_balanced_percent:.1f}% and {bala.model_balanced_percent:.1f}%. The reported capacity quantiles retain the raw-size tail.</div>
    <div class="accounting"><strong>Size accounting is part of the result.</strong> Figures 1–9 describe <em>estimated returned bytes</em> in the full nine-model study. FPC includes its source-pattern tags; BDI omits a format selector, and neither estimator emits a stream. These are incomplete physical footprints. The newer, round-trip-checked ResNet18 smoke experiment has complete canonical and local serialized accounting and appears separately in Figure S6. Its tensor and sample limits prevent network-wide generalization.</div>
    <nav aria-label="Report sections">'''+''.join(f'<a href="#{id}">{label}</a>' for id,label in [('setup','1 Setup'),('distribution','2 Distribution'),('capacity','3 Capacity'),('representation','4 Representation'),('layers','5 Models & layers'),('codecs','6 Codecs'),('tails','7 Tails'),('observations','8 Observations'),('appendix','9 Appendix')])+'''</nav>''')
    parts.append('''<section id="setup"><h2>1. Experimental setup</h2><p>The primary evidence is the complete <code>Results/bdi_fpc</code> experiment: nine saved checkpoints, learned parameters whose final name is <code>weight</code> (including normalization weights), and module-hook activations from 100 deterministic CIFAR-10 test images, seed 0, batch size one, CPU inference. Biases and running statistics are outside the weight population. All available models are included; overlapping smoke runs and package copies are not pooled as new observations.</p>
    <p>Weights use a tensor-aligned layout; every captured activation tensor is blocked independently. Main activation figures use <strong>module outputs only</strong>, keeping input hooks separate to avoid pooling both sides of an operation. Reused values observed at several outputs still count as several observations. These are captured tensor volumes, not unique addresses, execution traffic, or peak live memory. Input-hook and model-packed weight results are inventoried; input distributions appear in the detailed tables, while model-packed weights are excluded from the primary tensor-aligned comparison.</p>''')
    setupview=setup.copy()
    for c in ['weight_bytes','output_bytes']:setupview[c]=setupview[c].map(lambda n:f'{n/2**20:.2f}')
    parts.append(display_table(setupview,[('model','Model'),('weight_tensors','Weight tensors'),('output_modules','Output locations'),('weight_bytes','Weights MiB'),('output_bytes','Outputs MiB / 100 inputs'),('weight_blocks','FP32 W blocks'),('output_blocks','FP32 A blocks')],'Table 1. Scope and sample counts at 64 B, one codec population. Activation volumes include all 100 inputs; they are not resident-memory estimates.'))
    parts.append('''<p><strong>Representation.</strong> FP32 is little-endian IEEE-754 binary32. INT16/INT8 apply symmetric per-tensor dynamic fixed point, zero point zero, ties-to-even rounding and signed clamping. The full activation study quantizes each captured tensor independently; the newer smoke run uses a fixed two-pass activation calibration. Quantization accuracy was not evaluated. A B-byte block contains B/4 FP32, B/2 INT16 or B INT8 elements, so equal byte widths cover different numbers of values.</p>
    <p><strong>Tails and fallback.</strong> In the full study, incomplete final tensor blocks are included after zero padding to B; the histograms do not identify those blocks separately, so their removal cannot be reconstructed. Padding counts remain in the tables. The C estimators initialize BDI at raw width and cap FPC at raw width: s=B may be either a RAW selection or an equal-size estimate, while s&gt;B is impossible in those recorded returns. Uncapped candidate sizes are unavailable. No additional raw fallback is applied in this report. Quantization scales, tensor/container metadata and physical allocation granularity are outside the full-study accounting.</p>
    <p><strong>Statistics and weighting.</strong> A histogram frequency is a block count. F(c)=Σ n(s≤c)/Σ n(s); Pp is the smallest recorded integer byte size whose empirical CDF reaches p%. Thus the reported capacity actually covers the target fraction. Block-weighted summaries pool counts within a fixed representation, B and codec. Model-balanced CDFs average the nine per-model CDFs, not their ratios or quantiles. All models have the same 100 activation inputs; sample figures first calculate a byte saving for each model/input. No weights-once plus activations-across-100-inputs aggregate is used. Counts at different B and representations refer to different blocking populations, not independent replications.</p></section>''')
    parts.append('<section id="distribution"><h2>2. Overall compression distribution</h2>')
    parts.append(f(1,'The raw-size mass matters as much as the compressed body','Normalized frequencies at B=64 B; blue is BDI and ochre is FPC. Each panel pools the nine models by block count within the specified population and representation. Byte bins are inclusive integer ranges; exact raw width and expansion have separate bins. The gray band identifies s=B. Empty expansion bins reflect the estimators’ built-in cap, not evidence that an encoded stream never expands. Panel counts apply independently to each codec.','exact_model_histograms.csv; overall_distributions.csv'))
    parts.append(f'<p>At 64 B, the INT8 raw-size fraction is {q.raw_percent:.1f}% for BDI weights and {a.raw_percent:.1f}% for BDI outputs. The corresponding FPC fractions are {ov("weights","int8","fpc").raw_percent:.1f}% and {ov("activation_output","int8","fpc").raw_percent:.1f}%. A storage decision based only on the mean would discard this population.</p></section>')
    parts.append('<section id="capacity"><h2>3. Physical storage requirements under recorded accounting</h2>')
    parts.append(f(2,'Empirical capacity–coverage curves','F(c) is the percentage of blocks whose recorded estimate is at most capacity c. Rows separate weights and module-output activations; columns separate logical block widths. Color identifies representation, line style identifies codec. The curves are exact right-continuous steps derived from all observed frequencies. Dotted horizontal lines mark 50% and 95%; the vertical B marker is the raw block-size limit. Metadata omitted by the estimator must be accounted for separately before treating these thresholds as physical allocations.','empirical_cdf.csv'))
    parts.append(display_table(capacities,columns,'Table 2. Exact empirical capacity and coverage at 64 B, all models block weighted. P90/P95/P99 are integer coverage capacities. Counts include terminal-padded blocks.'))
    parts.append('<p>Coverage is a percentage of blocks within a fixed logical width, not a percentage of valid tensor bytes. Model-balanced capacities and every integer-byte threshold for 32/64/128 B are supplied in the appendix tables.</p></section>')
    parts.append('<section id="representation"><h2>4. Representation and block-size effects</h2>')
    parts.append(f(3,'Granularity changes relative-capacity coverage','The y-axis is the percentage of blocks fitting B/4 (squares), B/2 (circles), or 3B/4 (triangles), with the logical width B in bytes on x. Blue solid lines are BDI; ochre dashed lines are FPC. All nine models are block weighted, independently by role and representation. A relative capacity grows in absolute bytes with B. Coverage at the same relative budget often decreases as blocks grow; absolute capacities and counts are in overall_distributions.csv. P50 and P95 coincide with raw width in the aggregate configurations and are retained in Figure 7 rather than repeated as flat curves here.','overall_distributions.csv'))
    parts.append(display_table(per_element,[('role','Population'),('representation','Rep.'),('codec','Codec'),('representation_B_per_element','Raw B/element'),('encoded_B_per_element','Estimate B/element'),('percent_FP32','Final / FP32 (%)'),('lossless_saving_percent','Codec saving vs valid rep. (%)'),('padding_bytes','Padding B')],'Table 3. Representation width versus additional codec effect at B=64 B. Sizes sum first, then divide by represented element count; encoded estimates include the observed padding effect. FP32→INT16 halves raw element bytes and FP32→INT8 quarters them before lossless compression.'))
    parts.append('<p>INT8 can reduce total bytes while remaining difficult to compress further. FPC examines packed 32-bit words, so four arbitrary INT8 values do not necessarily form a small integer word. The representation comparison changes both the quantized values and the byte layout; these data do not isolate either cause.</p></section>')
    parts.append('<section id="layers"><h2>5. Model and layer variability</h2>')
    parts.append(f(4,'Model distributions expose what pooling hides','Every horizontal bar sums to 100% of one model/representation/codec population at B=64 B. B and F identify BDI and FPC. Top panels show weights; bottom panels show output activations. Categories are disjoint: (0,B/4], (B/4,B/2], (B/2,3B/4], (3B/4,B), {B}, and (B,∞). Raw width is excluded from the preceding interval. Expansion is retained as a category even though recorded legacy returns have none. This fixed-width view also directly corresponds to ≤16, ≤32 and ≤48 B thresholds.','model_distributions.csv'))
    parts.append(f(5,'Typical and difficult blocks at recorded layer locations','B=64 B and INT8. For each location, BDI and FPC show P50, P95, P99 and maximum bytes; the right-side numbers show blocks fitting ≤32 B, rounded for legibility. Fourteen evenly spaced recorded locations, including endpoints, are chosen independently for each model/population; full names, counts and all locations are in the layer table. Labels include module type. Weight order is parameter enumeration; activation order is module registration, not a measured execution schedule. Selected rows retain the original order, so unshown layers are gaps rather than contiguous network blocks.','figure05_selected_layers.csv; layer_distributions.csv'))
    parts.append('<p>The layer view identifies persistent heterogeneity without asserting where the blocks would reside in memory. Table rows preserve full recorded names and order, layer type, sample volume, percentile sizes and all four relative fit thresholds.</p></section>')
    parts.append('<section id="codecs"><h2>6. BDI versus FPC</h2>')
    parts.append(f(6,'Codec preference changes with model and representation','Matched-block frequencies at B=64 B: blue means BDI returned fewer bytes, gray means equal sizes, and ochre means FPC returned fewer bytes. The underlying paired-difference histograms retain one comparison per block, with no independent resampling or pairing by size. Fractions compare the saved accounting conventions; BDI’s omitted selector prevents treating them as a fully accounted encoded-stream contest. Exact counts and signed total-byte margins are supplied for all widths, models and roles. No per-block minimum or codec-selection oracle is constructed.','paired_codec_comparison.csv'))
    parts.append('<p>Codec preference is distribution dependent. The category-frequency supplement separates BDI block modes from FPC word patterns; those different denominators must not be compared as a single mode distribution. The full-study BDI estimator includes repeated 4-byte values and two-base footprint estimates, while its FPC estimates per-word pattern footprints. The newer smoke codecs use a distinct canonical encoding: BDI excludes repeated 4-byte mode and includes per-value base selectors; FPC includes zero runs. Figure S6 therefore demonstrates complete accounting in its own population, not a metadata-only adjustment to the full study.</p></section>')
    parts.append('<section id="tails"><h2>7. Tail and worst-case behavior</h2>')
    parts.append(f(7,'The upper tail frequently reaches the full logical width','Each cell is a discrete estimated-byte capacity at the labeled percentile or the observed maximum. Darker shade means a larger fraction of logical width B; the numeric label is in absolute bytes. Populations pool all nine models by block count, independently by codec, representation and width. Every maximum here is capped by the recorded estimator behavior. Tail counts and raw fractions distinguish common difficult blocks from a single outlier; full layer maxima identify all locations containing raw-size blocks.','overall_distributions.csv; layer_distributions.csv'))
    n99=int((over[over.role.isin(ROLES)].p99==over[over.role.isin(ROLES)]['max']).sum());nt=len(over[over.role.isin(ROLES)])
    parts.append(f'<p>P99 equals MAX in {n99} of {nt} primary population/representation/width/codec configurations. In those configurations, there is no hidden jump between P99 and the observed maximum. The original full study cannot identify the byte offset or input of an individual least-compressible block because it persisted histograms rather than per-block positions. Every tied worst-size layer is identifiable from its maximum and raw-block count. Figure S6 shows that adding recorded canonical metadata in the separate smoke experiment exposes expansion beyond B.</p></section>')
    parts.append('<section id="observations"><h2>8. Observations worth investigating</h2>')
    parts.append(f(8,'Element sparsity does not uniquely determine block compressibility','Left and middle: every recorded INT8 weight layer or output module at 64 B is a point, with zero-element fraction on x and the fraction of blocks fitting 32 B on y. BDI and FPC are separate. Points have equal visual weight; counts appear in legends and overlapping points retain transparency. Right: model-level element-weighted zero fractions versus block-weighted BDI coverage, with selected contrasting models labeled. These are associations across layers and workloads, not a controlled test of causality. Sparsity denominators count valid elements and exclude terminal zero padding.','layer_distributions.csv; model_distributions.csv; original model/layer zero statistics'))
    for m in ['googlenet','inception_v3']:
        d=sub(layer,role='weights',model=m,representation='int8',block_size=64,codec='bdi');zero=np.average(d.representation_zero_fraction,weights=d.element_count);ind=np.average(d.quantization_induced_zero_fraction,weights=d.element_count);orig=np.average(d.fp32_zero_fraction,weights=d.element_count)
        parts.append(f'<p><strong>{NAMES[m]} quantization effect.</strong> The saved weight statistics report {100*zero:.2f}% zero INT8 elements, of which {100*ind:.2f} percentage points are induced by quantization; FP32 zero fraction is {100*orig:.2f}%. The apparent compressibility is therefore tied to the quantized checkpoint values. The unusually large induced-zero population warrants a future numerical-accuracy check; footprint results alone do not establish acceptable accuracy.</p>')
    parts.append(f'<p><strong>Weighting sensitivity.</strong> At 32 B capacity for 64 B INT8 BDI weights, block-weighted coverage is {balw.block_weighted_percent:.2f}%, versus {balw.model_balanced_percent:.2f}% with equal model weights. For outputs the corresponding values are {bala.block_weighted_percent:.2f}% and {bala.model_balanced_percent:.2f}%. Figure S1 visualizes the complete difference; neither aggregation should silently stand in for the other.</p>')
    parts.append(f(9,'Which layers contribute the difficult blocks?','Within each model, INT8 BDI locations at 64 B are sorted by their number of raw-size blocks. x is the fraction of locations included; y is the fraction of all that model’s raw-size blocks accounted for. The diagonal would indicate equal contributions per location. This measures concentration of the population across layers and includes tensor-size effects; it does not measure compression rates alone or spatial adjacency. Ranked counts, shares and names are exported. Curves use every recorded location, not the Figure 5 subset.','raw_block_concentration.csv'))
    parts.append('<p><strong>Missing evidence.</strong> Full-study block positions, repeated-block identities and per-input block-size histograms were not saved. Consequently, contiguous spatial runs, redundancy and percentile stability across activation inputs cannot be recovered. Per-input aggregate byte saving is available and shown in Figure S5. Memory banks, placement, latency, energy, bandwidth and peak live allocation were not measured; these distributions do not establish an architecture or its benefit.</p></section>')
    parts.append('<section id="appendix"><h2>9. Detailed results appendix</h2><p>Supplementary figures retain the same accounting as the primary study except Figure S6. The HTML embeds every figure and the reference tables and opens offline. Exported plots and full CSV tables accompany it; the large layer table is provided as a file rather than thousands of unreadable rows in the main report.</p>')
    supplementary=[('S1','S01_aggregation_sensitivity','Aggregation changes capacity coverage','Solid lines pool all blocks; dashed lines average the nine within-model empirical CDFs. Both use INT8 and B=64 B, with independent BDI/FPC curves. Equal model weight changes the mixture without changing any observation.','empirical_cdf.csv; model_balanced_capacities.csv'),('S2','S02_weight_model_cdfs','All-model weight CDFs','Each panel uses all weight blocks of one model at B=64 B. The six exact curves compare three representations and two codecs; counts and capacities appear in the model table.','exact_model_histograms.csv; model_distributions.csv'),('S3','S03_output_model_cdfs','All-model output-activation CDFs','Each panel pools output observations from the same 100 inputs for one model at B=64 B. Separate input-hook populations are included in CSVs.','exact_model_histograms.csv; model_distributions.csv'),('S4','S04_codec_category_frequency','Recorded categories have different denominators','At INT8, B=64 B, each row is a model. BDI cells are percentages of blocks in the selected mode; FPC cells are percentages of all source 32-bit words recognized by the estimator instrumentation, including words in blocks subsequently capped to raw width. The shared small-value branch is split into 001/010 at magnitude 0x0F for counts only. Categories are not a byte-saving decomposition; labels bXdY abbreviate base width X bytes and delta width Y bytes.','codec_modes.csv'),('S5','S05_activation_input_variability','Variation across the 100 observed inputs','One byte-saving observation per model/input, output hooks only, INT8 and B=64 B. Boxes span input P25–P75, the line is the median and whiskers span the observed minimum–maximum (no outliers are omitted). Saving is 100×(1−sum estimates/sum padded bytes) within that input. This is a distribution of per-input total byte savings, not a per-block percentile distribution.','activation_per_input_64B.csv'),('S6','S06_smoke_encoded_accounting','Separate smoke evidence: metadata exposes expansion','Round-trip-checked ResNet18 smoke data only: at most four weight tensors, four captured output tensors per input, two inputs and 512 source bytes per tensor. Plot: complete 64 B blocks only, three representations, each codec independently. Solid lines use canonical bytes including mode/prefix bits, BDI base selectors and byte alignment; dashed lines use actual F1/B1 serialized stream length including the seven-byte local frame. Neither is payload-only. RAW modes remain codec outputs with their metadata and may exceed 64 B; no external raw fallback is applied. Partial tails are unpadded and excluded here but preserved separately in the evidence CSV. Canonical/serialized summaries also cover 32 and 128 B. The 512-byte cap is applied after representation, so the same byte limit can cover different scalar spans across representations. These limits select tensor prefixes and are not representative network-wide measurements.','Results2/phase1_smoke_v2/raw; phase1_smoke_block_evidence.csv; phase1_smoke_summary.csv')]
    for n,name,title,cap,source in supplementary:parts.append(figure(n,name,title,cap,source))
    parts.append('<h3>Complete configuration tables</h3>')
    cols=[('role','Population'),('representation','Rep.'),('block_size','B'),('codec','Codec'),('blocks','Blocks'),('p50','P50 B'),('p90','P90 B'),('p95','P95 B'),('p99','P99 B'),('max','MAX B'),('raw_percent','Raw (%)'),('expanded_percent','Expanded (%)')]
    parts.append(display_table(over,cols,'Table A1. All available full-study roles, representations, widths and codecs, block weighted. Expansion is zero because estimator output is capped, not because uncapped candidates cannot expand.'))
    parts.append('<details><summary>Table A2. All nine models at 64 B (162 configurations)</summary>')
    parts.append(display_table(sub(models,block_size=64),[('model','Model')]+cols,'Table A2. Every model, representation, codec and captured population at B=64 B. The accompanying model CSV includes all three widths and padding totals.'));parts.append('</details>')
    sm=table('phase1_smoke_summary');sm=sub(sm,block_size=64,is_tail=False)
    parts.append('<h3>Smoke accounting reference at 64 B</h3>')
    parts.append(display_table(sm,[('role','Population'),('representation','Rep.'),('codec','Codec'),('size_basis','Accounting'),('blocks','Blocks'),('p50','P50 B'),('p95','P95 B'),('p99','P99 B'),('max','MAX B'),('expanded_percent','Expanded (%)')],'Table A3. Separate bounded ResNet18 experiment; all selected complete 64 B blocks. No mixing with the full-study data.'))
    worst=[]
    for k,g in smoke[(smoke.logical_block_bytes==64)&(~smoke.is_tail)].groupby(['data_role','representation','codec']):
        maximum=g.canonical_codec_bytes.max();tied=g[g.canonical_codec_bytes==maximum].sort_values('block_id');q=tied.iloc[0]
        worst.append({'role':k[0],'representation':k[1],'codec':k[2],'block_id':int(q.block_id),'layer':q.layer_name,'sample_id':q.sample_id,'offset':int(q.source_byte_offset),'canonical_B':int(maximum),'serialized_B':int(q.serialized_stream_bytes),'tied_max_blocks':len(tied)})
    worst=pd.DataFrame(worst);worst.to_csv(OUT/'tables/smoke_worst_block_examples.csv',index=False)
    parts.append('<details><summary>Table A4. Identified worst-size smoke blocks and tie counts</summary>')
    parts.append(display_table(worst,[('role','Population'),('representation','Rep.'),('codec','Codec'),('block_id','Block ID'),('layer','Recorded layer'),('sample_id','Input ID'),('offset','Source offset B'),('canonical_B','Canonical B'),('serialized_B','Serialized B'),('tied_max_blocks','Blocks tied at max')],'Table A4. One deterministic representative of every canonical maximum at 64 B in the bounded smoke experiment, selecting the lowest saved block ID among ties. Offsets refer to represented tensor prefixes; input ID is absent for weights. All tied blocks remain in the evidence CSV.'));parts.append('</details>')
    parts.append('<h3>Supporting files and reproducibility</h3><ul>')
    for name,description in [('overall_distributions','All 54 aggregate configurations; exact percentiles, fit fractions, raw/expansion mass'),('model_distributions','All 486 model configurations; sizes, counts and padding'),('layer_distributions','Every weight layer and activation input/output location; percentiles, fits, type and sparsity'),('exact_model_histograms','Exact frequencies, preserving each model, role, representation, width and codec'),('empirical_cdf','Every integer-byte capacity with block-weighted and model-balanced coverage'),('model_balanced_capacities','Discrete coverage thresholds for equal-weight model mixtures'),('paired_codec_comparison','Matched codec win fractions and total signed byte margins'),('codec_modes','BDI block modes and FPC source-word counters'),('activation_per_input_64B','All 100 input observations per model, representation and codec'),('raw_block_concentration','Ranked contribution of layers to raw-size blocks'),('quantization_vs_codec','Element width and additional compression effects'),('phase1_smoke_summary','Separate canonical and serialized evidence including tail strata'),('phase1_smoke_block_evidence','Recorded smoke block IDs, offsets, layers, sizes and accounting'),('source_hashes','Original paths, byte lengths and SHA-256 hashes')]:
        parts.append(f'<li><a href="tables/{name}.csv">{name}.csv</a> — {description}.</li>')
    parts.append(f'''</ul><p>Reproduce with <code>python professor_report/generate_report.py --refresh</code> from the workspace root after installing the listed analysis dependencies. This reads saved results and runs no model inference or compression. Omit <code>--refresh</code> to redraw from the exported summaries. <a href="README.md">README</a> · <a href="generate_report.py">Figure and HTML generator</a> · <a href="analyze.py">Exact analysis</a> · <a href="validation.json">Validation evidence</a> · <a href="source_inventory.json">Workspace inventory</a>.</p>
    <p><strong>Evidence checks.</strong> {validation['check_count']} passed assertions verify histogram identities, count and byte agreement with independent summaries, exact codec pairing and total margins, pattern denominators, all 100 sample inputs, and saved smoke round-trip/accounting flags. The original experiment files are read only; hashes record the analyzed inputs. No synthetic preview observation enters the report.</p></section><footer>Empirical compression characterization · All percentages state their population and accounting basis · No hardware performance or numerical-accuracy claim</footer>''')
    css='''*{box-sizing:border-box}html{scroll-behavior:auto}body{margin:0;background:#fff;color:#222;font-family:Georgia,"Times New Roman",serif;font-size:16px;line-height:1.6}main{max-width:1200px;margin:auto;padding:48px 44px 60px}header{border-bottom:2px solid #333;padding-bottom:22px;margin-bottom:22px}h1{font-size:39px;line-height:1.18;font-weight:500;margin:14px 0 16px;letter-spacing:-.6px}h2{font-size:25px;line-height:1.3;margin:38px 0 14px;font-weight:500;border-bottom:1px solid #ccc;padding-bottom:9px}h3{font:600 15px/1.4 Arial,sans-serif;margin:0 0 10px}.eyebrow,.date,.subtitle,nav,.source,.table-caption,summary,footer{font-family:Arial,sans-serif}.eyebrow{font-size:11px;letter-spacing:1.6px;color:#555}.subtitle{font-size:15px;line-height:1.5;max-width:880px}.date{font-size:12px;color:#666}.abstract{font-size:17px;border-left:3px solid #555;padding:0 18px;margin:22px 0}.accounting{font-size:14px;line-height:1.55;padding:14px 18px;background:#f7f7f7;border:1px solid #ddd}nav{display:flex;gap:7px 18px;flex-wrap:wrap;border-bottom:1px solid #ddd;padding:20px 0;font-size:12px}a{color:#315775;text-decoration:none}a:hover{text-decoration:underline}p{margin:12px 0}figure{margin:26px 0 30px;padding:14px 0 18px;border-bottom:1px solid #ddd;break-inside:avoid}figure img{width:100%;height:auto;display:block}figcaption{font-size:14px;line-height:1.5;max-width:1080px;margin:10px 0 0}.source{display:block;font-size:11px;color:#666;margin-top:7px}code{font:12px Consolas,monospace;overflow-wrap:anywhere}.table-wrap{width:100%;overflow-x:auto;margin-top:18px}.data{border-collapse:collapse;width:100%;font:11px/1.4 Arial,sans-serif;font-variant-numeric:tabular-nums}.data th{border-top:1px solid #333;border-bottom:1px solid #777;font-weight:600;white-space:normal;min-width:52px;background:#f7f7f7}.data td,.data th{text-align:right;padding:7px 6px}.data td:first-child,.data th:first-child{text-align:left}.data tbody tr:nth-child(even){background:#fafafa}.data tbody tr:last-child td{border-bottom:1px solid #777}.table-caption{font-size:12px;line-height:1.5;color:#555;margin:9px 0 18px}summary{cursor:pointer;font-size:14px;margin:20px 0 8px}ul{padding-left:22px;font-size:14px}li{margin:6px 0}footer{font-size:11px;border-top:1px solid #999;margin-top:40px;padding-top:14px;color:#666}@media(max-width:760px){main{padding:25px 18px}h1{font-size:29px}h2{font-size:22px}body{font-size:15px}figcaption{font-size:13px}.abstract{font-size:16px}}@media print{@page{size:A4;margin:14mm}main{max-width:none;padding:0}body{font-size:10pt;line-height:1.4}h1{font-size:23pt}h2{font-size:15pt;margin-top:20pt}h3{font-size:10pt}header{padding-bottom:12pt}.abstract{font-size:11pt}.accounting{font-size:9pt}nav{display:none}figure{margin:14pt 0;page-break-inside:avoid;break-inside:avoid}figcaption{font-size:9pt}.source{font-size:7pt}.source a{display:none}figure img{max-height:220mm;object-fit:contain}.table-wrap{overflow:visible}.data{font-size:7pt}.data th,.data td{padding:4pt 3pt;min-width:0}.table-caption{font-size:8pt}thead{display:table-header-group}tr{break-inside:avoid}a{color:inherit}footer{font-size:7pt}details{display:none}section{break-inside:auto}h2,h3{break-after:avoid}p{orphans:3;widows:3}ul{font-size:9pt}}'''
    doc='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DNN block compression — empirical distributions</title><style>'+css+'</style></head><body><main>'+''.join(parts)+'</main></body></html>'
    (OUT/'report_professor.html').write_text(doc,encoding='utf-8')
    (OUT/'figure_index.json').write_text(json.dumps([{'number':str(k),'stem':v} for k,v in files.items()]+[{'number':x[0],'stem':x[1]} for x in supplementary],indent=2))
    print('Wrote standalone report:',OUT/'report_professor.html',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');parser.add_argument('--html-only',action='store_true');args=parser.parse_args()
    if args.refresh:
        from analyze import analyze
        analyze()
    if args.refresh or not (OUT/'tables/revision_distribution_statistics.csv').exists():
        from revision_analysis import build
        build()
    from revision_report import build_report
    build_report(reuse_figures=args.html_only)

if __name__=='__main__':main()



