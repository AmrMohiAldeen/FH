"""Revised research figures, designed at A4 reading size from existing evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter
from generate_report import OUT,ROOT,FIG,NAMES,RNAME,REPS,CODECS,ROLES,WIDTHS,sub,row,table

REP={'fp32':'#345f8a','int16':'#ac7635','int8':'#3a806b'}
CC={'bdi':'#345f8a','fpc':'#ac7635'}
BINCOL=['#345f8a','#779eb8','#a9c2c9','#e1e8e5','#999999','#a5544a']
BINLAB=['(0, B/4]','(B/4, B/2]','(B/2, 3B/4]','(3B/4, B)','Exactly B','Above B']
ORDER=[]

def style():
    plt.rcParams.update({'font.family':['Arial','DejaVu Sans','sans-serif'],'font.size':10,'axes.titlesize':10.5,'axes.labelsize':10,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'grid.color':'#dedede','grid.linewidth':.5,'svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})

def save(fig,stem):
    FIG.mkdir(exist_ok=True)
    for ext in ['svg','pdf','png']:fig.savefig(FIG/f'{stem}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig);print('Exported',stem,flush=True);return stem

def axis(ax,percent=True,limit=100):
    ax.set_axisbelow(True);ax.grid(axis='y')
    if percent:ax.set_ylim(0,limit);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))

def short_n(n):return f'{n/1e6:.2f}M' if n>=1e6 else f'{n/1e3:.1f}k' if n>=10000 else f'{int(n):,}'
def model_name(m):return NAMES[m].replace('ConvNeXtV2 Nano','ConvNeXtV2 N.')
def rep_legend(fig):
    h=[Line2D([0],[0],color=REP[r],lw=2,label=r.upper()) for r in REPS]+[Line2D([0],[0],color='#222',ls=ls,lw=2,label=c.upper()) for c,ls in [('bdi','-'),('fpc','--')]]
    fig.legend(handles=h,loc='outside upper center',ncol=5,frameon=False)

def histogram(hist,dist,rep='int8',stem='01_size_histograms'):
    fig,axs=plt.subplots(2,2,figsize=(8,6.9),layout='constrained')
    labels=['1-8','9-16','17-24','25-32','33-40','41-48','49-56','57-63','64','>64']
    spans=[(1,8),(9,16),(17,24),(25,32),(33,40),(41,48),(49,56),(57,63),(64,64),(65,999)]
    for j,ro in enumerate(ROLES):
        note=[]
        for c in CODECS:
            q=row(dist,level='overall',role=ro,representation=rep,block_size=64,codec=c)
            note.append(f'{c.upper()}: <B {q.compressed_percent:.2f}% | =B {q.raw_percent:.2f}% | >B {q.expanded_percent:.2f}%')
        for i in range(2):
            ax=axs[i,j]
            for ci,c in enumerate(CODECS):
                h=sub(hist,role=ro,representation=rep,block_size=64,codec=c).groupby('returned_bytes').block_count.sum();x=h.index.to_numpy();n=h.to_numpy()
                vals=[100*n[(x>=a)&(x<=b)].sum()/n.sum() for a,b in spans]
                upto=10 if i==0 else 8
                ax.bar(np.arange(upto)+(ci-.5)*.38,vals[:upto],.37,color=CC[c],hatch='' if c=='bdi' else '//',edgecolor='white',linewidth=.3)
            if i==0:
                ax.set_ylim(0,105);ax.axvspan(7.5,8.5,color='#eee',zorder=-1)
                ax.set_title(f'{RNAME[ro]} / {rep.upper()}\nAll blocks: n={short_n(int(q.blocks))} per codec')
                ax.text(.02,.97,'\n'.join(note),transform=ax.transAxes,va='top',fontsize=7.3,bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
            else:
                ax.set_ylim(0,max(.01,max(ax.get_ylim())*1.08));ax.set_title('Compressed portion (s < 64 B)')
            upto=10 if i==0 else 8;ax.set_xticks(range(upto),labels[:upto],rotation=40,ha='right',fontsize=8)
            ax.set_ylabel('All blocks (%)');ax.set_xlabel('Returned-byte interval (inclusive)');axis(ax,False)
            ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0 if i==0 else 2 if ax.get_ylim()[1]<1 else 1))
    fig.legend(handles=[Patch(facecolor=CC[c],hatch='' if c=='bdi' else '//',label=c.upper()) for c in CODECS],loc='outside upper center',ncol=2,frameon=False)
    return save(fig,stem)

def cdf_page(cdf,role):
    fig,axs=plt.subplots(3,2,figsize=(8,7.6),layout='constrained')
    for i,b in enumerate(WIDTHS):
        notes=[]
        for j in range(2):
            ax=axs[i,j]
            for r in REPS:
                values=[]
                for c in CODECS:
                    g=sub(cdf,role=role,representation=r,block_size=b,codec=c).sort_values('capacity_bytes')
                    if j:g=g[g.capacity_bytes<b]
                    xx=g.capacity_bytes.to_numpy();yy=g.block_weighted_percent.to_numpy()
                    if not j:xx=np.r_[xx,b*1.04];yy=np.r_[yy,100]
                    ax.step(xx,yy,where='post',color=REP[r],ls='-' if c=='bdi' else '--',lw=1.8)
                    q=row(cdf,role=role,representation=r,block_size=b,codec=c,capacity_bytes=b//2)
                    values.append(q.block_weighted_percent)
                    ax.plot(b/2,q.block_weighted_percent,'o' if c=='bdi' else 's',color=REP[r],ms=3.4)
                display=lambda v:'<0.01' if 0<v<.005 else f'{v:.2f}'
                if not j:notes.append(f'{r.upper()}: {display(values[0])} / {display(values[1])}%')
            for f in [.25,.5,.75]:ax.axvline(b*f,color='#aaa',lw=.7,ls=':' if f!=.5 else '-.')
            if not j:
                ax.axvline(b,color='#999',lw=.5,zorder=1);ax.text(.02,.98,'Fit B/2: BDI / FPC\n'+'\n'.join(notes),transform=ax.transAxes,va='top',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
            axis(ax,True,100 if j==0 else 60);ax.set_xlim(0,b*1.04 if not j else b-1)
            ticks=[0,b/4,b/2,3*b/4,b] if not j else [0,b/4,b/2,3*b/4,b-1]
            ax.set_xticks(ticks,[str(int(x)) for x in ticks]);ax.set_title(f'B = {b} bytes / '+('complete CDF' if j==0 else 'before raw-size jump'))
            ax.set_xlabel('Estimated capacity (bytes)');ax.set_ylabel('Blocks that fit (%)')
        notes=[]
    rep_legend(fig)
    return save(fig,'02_empirical_cdfs_'+('weights' if role=='weights' else 'outputs'))

def coverage(models,rep='int8'):
    fig,axs=plt.subplots(2,2,figsize=(8,7.0),layout='constrained')
    for i,ro in enumerate(ROLES):
        for j,c in enumerate(CODECS):
            ax=axs[i,j];arr=[]
            for m in ORDER:
                vals=[]
                for b in WIDTHS:
                    q=row(models,role=ro,model=m,representation=rep,block_size=b,codec=c)
                    vals.extend([q.fit_25,q.fit_50,q.fit_75])
                arr.append(vals)
            a=np.array(arr);ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            for y in range(9):
                for x in range(9):ax.text(x,y,f'{a[y,x]:.0f}',ha='center',va='center',fontsize=7.7,color='white' if a[y,x]>60 else '#222')
            ax.set_xticks(range(9),['¼','½','¾']*3);ax.set_yticks(range(9),[model_name(m) for m in ORDER] if j==0 else ['']*9,fontsize=8)
            for xx in [2.5,5.5]:ax.axvline(xx,color='white',lw=2)
            ax.set_title(f'{RNAME[ro]} / {c.upper()} / {rep.upper()}')
            for center,b in zip([1,4,7],WIDTHS):ax.text(center,-.13,f'{b} B',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
            ax.set_xlabel('Capacity within each logical width',labelpad=24,fontsize=9)
    fig.suptitle('Cell = blocks fitting capacity (%) / common scale 0-100%',fontsize=10)
    return save(fig,'03_capacity_coverage_'+rep)

def quantization(per):
    fig,axs=plt.subplots(1,2,figsize=(8,3.9),layout='constrained')
    colors=['#777777','#dedede','#7d9fac']
    for ax,ro in zip(axs,ROLES):
        labels=[]
        for i,(r,c) in enumerate([(r,c) for r in REPS for c in CODECS]):
            q=row(per,role=ro,representation=r,codec=c);width=q.representation_B_per_element;final=q.percent_FP32
            components=[final,100-width/4*100,width/4*100-final]
            bottom=0
            for v,col in zip(components,colors):ax.bar(i,v,bottom=bottom,color=col,width=.73,edgecolor='white',linewidth=.3);bottom+=v
            ax.text(i,final/2,f'{final:.2f}',ha='center',va='center',fontsize=8.1,color='white' if final>30 else '#111')
            labels.append(r.upper()+'\n'+c.upper())
        ax.set_xticks(range(6),labels,fontsize=8);axis(ax);ax.set_ylabel('FP32 baseline bytes (%)');ax.set_title(RNAME[ro]);ax.set_xlabel('Representation and independent codec / B=64 B')
    fig.legend(handles=[Patch(color=co,label=lab) for co,lab in zip(colors,['Estimated bytes retained','Element-width reduction','Additional codec saving'])],loc='outside upper center',ncol=3,frameon=False,fontsize=8.5)
    return save(fig,'03b_quantization_vs_compression')

def model_bars(models):
    fig,axs=plt.subplots(1,2,figsize=(8,7.0),layout='constrained')
    for j,(ax,ro) in enumerate(zip(axs,ROLES)):
        for mi,m in enumerate(ORDER):
            for ci,c in enumerate(CODECS):
                q=row(models,role=ro,model=m,representation='int8',block_size=64,codec=c);left=0;y=mi*2.8+ci
                for k,col in enumerate(BINCOL):
                    v=q[f'bin_{k+1}'];ax.barh(y,v,left=left,height=.82,color=col,edgecolor='white',lw=.2,hatch='//' if k==3 else None);left+=v
                ax.text(-3,y,'B' if c=='bdi' else 'F',ha='right',va='center',fontsize=8)
                ax.text(102,y,f'{q.raw_percent:.2f}',va='center',fontsize=8)
        ax.set_yticks(np.arange(9)*2.8+.5,[model_name(m) for m in ORDER] if j==0 else ['']*9,fontsize=8.5);ax.invert_yaxis();ax.set_xlim(-5,122);ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_title(f'{RNAME[ro]} / INT8 / B=64 B');ax.text(104,-1.35,'Raw %',fontsize=8,weight='bold');ax.set_xlabel('Blocks in size category (%)');ax.grid(axis='x',alpha=.5);ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=c,label=l,hatch='//' if i==3 else None) for i,(c,l) in enumerate(zip(BINCOL,BINLAB))],loc='outside upper center',ncol=3,frameon=False,fontsize=8.8)
    return save(fig,'04_model_size_categories')

def select_layers(layer):
    selections=[]
    for m in ['resnet18','inception_v3']:
        for ro in ROLES:
            d=sub(layer,model=m,role=ro,representation='int8',block_size=64)
            b=sub(d,codec='bdi').set_index('layer');f=sub(d,codec='fpc').set_index('layer')
            reasons={}
            def choose(name,reason):reasons.setdefault(name,[]).append(reason)
            choose(b.fit_50.idxmax(),'best BDI half-capacity coverage')
            choose(f.fit_50.idxmax(),'best FPC half-capacity coverage')
            choose(b.raw_blocks.idxmax(),'largest BDI raw-block contributor')
            choose((b.fit_50+f.fit_50).idxmin(),'least half-capacity coverage (ties: saved row order)')
            choose((b.fit_50-f.fit_50).abs().idxmax(),'largest BDI-FPC half-capacity gap')
            # Explicitly retain a useful example of each recorded operator type.
            for typ,g in b.groupby('module_type'):
                if typ in ['Conv2d','BatchNorm2d','Linear','ReLU']:
                    score=(g.fit_50+f.loc[g.index,'fit_50'])/2;choose(score.idxmax(),f'{typ}: highest mean half-capacity coverage')
            for name,why in reasons.items():
                for c in CODECS:
                    q=row(d,layer=name,codec=c).to_dict();q['selection_reason']='; '.join(why);selections.append(q)
    d=pd.DataFrame(selections);d.to_csv(OUT/'tables/revision_selected_layers.csv',index=False);return d

def brief_layer(q,with_model=False):
    name=q.layer.removesuffix('.weight').replace('Mixed_','M').replace('.branch','/br').removesuffix('.conv').removesuffix('.bn')
    typ={'BatchNorm2d':'BN','Conv2d':'Conv','Linear':'FC','ReLU':'ReLU'}.get(q.module_type,q.module_type)
    pre=('Res' if q.model=='resnet18' else 'Inc' if q.model=='inception_v3' else model_name(q.model))+' ' if with_model else ''
    return f'{pre}#{int(q.order):03d} {name} [{typ}]'

def selected_layers(selected):
    fig,axs=plt.subplots(2,1,figsize=(8,7.5),layout='constrained')
    for ax,ro in zip(axs,ROLES):
        d=sub(selected,role=ro,codec='bdi').sort_values(['model','order']);labels=[]
        for i,(_,q) in enumerate(d.iterrows()):
            f=row(selected,role=ro,model=q.model,layer=q.layer,codec='fpc');labels.append(brief_layer(q,True))
            ax.plot([q.fit_50,f.fit_50],[i,i],color='#999',lw=1)
            ax.plot(q.fit_50,i,'o',color=CC['bdi'],ms=5);ax.plot(f.fit_50,i,'s',color=CC['fpc'],ms=4.5)
            ax.text(102,i,f'{q.fit_50:.1f}/{f.fit_50:.1f}',va='center',fontsize=7.7)
        ax.set_yticks(range(len(labels)),labels,fontsize=8.2);ax.invert_yaxis();ax.set_xlim(-2,124);ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.grid(axis='x');ax.set_title(f'{RNAME[ro]} / meaningful recorded locations / INT8, 64 B');ax.set_xlabel('Blocks fitting 32 B (%) / right: BDI / FPC')
    fig.legend(handles=[Line2D([0],[0],color=CC[c],marker=mk,ls='',label=c.upper()) for c,mk in [('bdi','o'),('fpc','s')]],loc='outside upper center',ncol=2,frameon=False)
    return save(fig,'05_layer_percentiles')

def codec_comparison(margins):
    fig,axs=plt.subplots(2,2,figsize=(8,7.2),layout='constrained')
    for i,ro in enumerate(ROLES):
        ax,mag=axs[i]
        for mi,m in enumerate(ORDER):
            q=row(margins,level='model',role=ro,model=m,representation='int8',block_size=64);left=0
            for v,co in [(q.bdi_win_percent,CC['bdi']),(100*q.tie_blocks/q.blocks,'#ccc'),(q.fpc_win_percent,CC['fpc'])]:ax.barh(mi,v,left=left,color=co,height=.75);left+=v
            for ci,c in enumerate(CODECS):
                v=q[c+'_mean_advantage_on_win'];mag.barh(mi+(ci-.5)*.3,v,height=.28,color=CC[c]);mag.text(v+.3,mi+(ci-.5)*.3,f'{v:.1f}',fontsize=7.7,va='center')
        for a in [ax,mag]:a.set_yticks(range(9),[model_name(m) for m in ORDER] if a is ax else ['']*9,fontsize=8.5);a.invert_yaxis();a.grid(axis='x');a.set_axisbelow(True)
        ax.set_xlim(0,100);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_title(f'{RNAME[ro]} / matched win frequency');ax.set_xlabel('Matched blocks (%)')
        mag.set_xlim(0,70);mag.set_title('Mean advantage when codec wins');mag.set_xlabel('BDI or FPC advantage (bytes / win)')
    fig.legend(handles=[Patch(color=co,label=l) for co,l in [(CC['bdi'],'BDI smaller'),('#ccc','Equal size'),(CC['fpc'],'FPC smaller')]],loc='outside upper center',ncol=3,frameon=False)
    return save(fig,'06_paired_codec_wins')

def conditional(dist):
    fig,axs=plt.subplots(2,2,figsize=(8,6.8),layout='constrained')
    for i,ro in enumerate(ROLES):
        for ci,c in enumerate(CODECS):
            ax=axs[i,ci];ys=[]
            for j,r in enumerate(REPS):
                q=row(dist,level='overall',role=ro,representation=r,block_size=64,codec=c);y=j
                ax.plot([q.compressed_p10,q.compressed_p90],[y,y],color=REP[r],lw=3)
                for col,mk in [('compressed_p10','|'),('compressed_p50','o'),('compressed_p90','|')]:ax.plot(q[col],y,mk,color=REP[r],ms=8)
                ax.text(67,y,f'{q.compressed_percent:.2f}%\n{short_n(int(q.compressed_blocks))}',fontsize=8,va='center')
                ys.append(f'{r.upper()}\nRaw {q.raw_percent:.2f}%')
            ax.set_yticks(range(3),ys,fontsize=9);ax.invert_yaxis();ax.set_xlim(0,88);ax.set_xticks([0,16,32,48,64]);ax.grid(axis='x');ax.set_title(f'{RNAME[ro]} / {c.upper()}');ax.axvline(64,color='#777',ls=':',lw=.8);ax.set_xlabel('Returned bytes among s < B only');ax.text(67,-.55,'Compressed\nfraction / n',fontsize=8,ha='left')
    fig.suptitle('B = 64 B: conditional P10 - median - P90 (only successful blocks)',fontsize=10.5)
    return save(fig,'07_capacity_and_tail_sizes')

def sparsity(layer):
    fig,axs=plt.subplots(2,2,figsize=(8,6.7),layout='constrained')
    for i,ro in enumerate(ROLES):
        for j,c in enumerate(CODECS):
            ax=axs[i,j];d=sub(layer,role=ro,representation='int8',block_size=64,codec=c)
            # Binning reduces overplotting without dropping observations.
            bins=np.arange(0,105,5);a,xe,ye=np.histogram2d(100*d.representation_zero_fraction,d.fit_50,bins=[bins,bins]);mask=np.ma.masked_where(a.T==0,a.T)
            im=ax.pcolormesh(xe,ye,mask,cmap='Blues',norm=LogNorm(vmin=1,vmax=1000),shading='flat')
            ax.set_facecolor('#fbfbfb');ax.set_xlim(0,100);ax.set_ylim(0,100);ax.set_title(f'{RNAME[ro]} / {c.upper()} / {len(d):,} locations');ax.set_xlabel('Zero-valued elements (%)');ax.set_ylabel('Blocks fitting 32 B (%)');ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    fig.colorbar(im,ax=axs,location='right',shrink=.8,label='Locations per 5% × 5% bin (log scale)')
    return save(fig,'08_sparsity_and_role_comparison')

def difficult(layer):
    fig,axs=plt.subplots(2,2,figsize=(8,7.2),layout='constrained');rank=[]
    palette=['#345f8a','#7eaa8d','#ae7938','#a76e83','#5e8fa5','#87678d','#707070','#9b9271','#668071']
    for j,ro in enumerate(ROLES):
        ax=axs[0,j];d=sub(layer,role=ro,representation='int8',block_size=64,codec='bdi')
        for m,co in zip(ORDER,palette):
            g=sub(d,model=m).sort_values(['raw_blocks','layer'],ascending=[False,True]);N=g.raw_blocks.sum();x=100*np.arange(1,len(g)+1)/len(g);y=100*g.raw_blocks.cumsum()/N
            ax.plot(np.r_[0,x],np.r_[0,y],lw=1.4,color=co,label=model_name(m))
            for rr,(_,q) in enumerate(g.iterrows(),1):rank.append({'role':ro,'model':m,'rank':rr,'layer':q.layer,'raw_blocks':q.raw_blocks,'raw_percent':q.raw_percent,'share_within_model_percent':100*q.raw_blocks/N,'cumulative_percent':float(y.iloc[rr-1])})
        ax.plot([0,100],[0,100],ls=':',color='#999',lw=.8);axis(ax);ax.set_xlim(0,100);ax.set_title(RNAME[ro]);ax.set_xlabel('Locations ranked by raw count (%)');ax.set_ylabel('Cumulative raw-size blocks (%)')
        g=d.sort_values(['raw_blocks','layer'],ascending=[False,True]).head(7);N=d.raw_blocks.sum();bottom=axs[1,j];labs=[]
        for k,(_,q) in enumerate(g.iterrows()):
            labs.append(model_name(q.model).replace('Inception v3','Inc').replace('VGG16-BN','VGG')+f' #{int(q.order):03}')
            share=100*q.raw_blocks/N;bottom.barh(k,share,color='#c0c0c0',height=.6);bottom.plot(q.raw_percent,k,'o',color='#345f8a',ms=4);bottom.text(102,k,short_n(q.raw_blocks),fontsize=8,va='center')
        bottom.set_yticks(range(len(g)),labs,fontsize=8);bottom.invert_yaxis();bottom.set_xlim(0,128);bottom.set_xticks([0,25,50,75,100]);bottom.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));bottom.set_title('Largest contributors: rate versus count');bottom.set_xlabel('Raw rate (dot) / total raw-count share (bar)');bottom.grid(axis='x',alpha=.5);bottom.set_axisbelow(True)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False,fontsize=8.6)
    pd.DataFrame(rank).to_csv(OUT/'tables/revision_raw_block_concentration.csv',index=False)
    return save(fig,'09_raw_block_concentration')

def model_summary(models):
    fig,axs=plt.subplots(2,2,figsize=(8,6.8),layout='constrained')
    cols=['Compress','Fit ½ B','Byte saving','Raw']
    for i,ro in enumerate(ROLES):
        for j,c in enumerate(CODECS):
            ax=axs[i,j];a=[]
            for m in ORDER:
                q=row(models,role=ro,model=m,representation='int8',block_size=64,codec=c);a.append([100-q.raw_percent,q.fit_50,100*(1-q.estimated_bytes/q.valid_bytes),q.raw_percent])
            a=np.array(a);ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            for y in range(9):
                for x in range(4):
                    value=a[y,x];display=f'{value:.1e}' if -.005<value<0 else f'{value:.2f}'
                    ax.text(x,y,display,va='center',ha='center',fontsize=8.6,color='white' if value>65 else '#111')
            ax.set_xticks(range(4),cols,rotation=20,ha='right',fontsize=8.8);ax.set_yticks(range(9),[model_name(m) for m in ORDER] if j==0 else ['']*9,fontsize=8.5);ax.set_title(f'{RNAME[ro]} / {c.upper()} / INT8, 64 B')
    return save(fig,'S09_model_findings_summary')

def full_layers(layer):
    pages=[];manifest=[]
    for m in ['resnet18','inception_v3']:
        for ro in ROLES:
            base=sub(layer,model=m,role=ro,representation='int8',block_size=64,codec='bdi').sort_values('order')
            chunks=[base.iloc[ix] for ix in np.array_split(np.arange(len(base)),int(np.ceil(len(base)/53)))]
            preceding=0
            for idx,chunk in enumerate(chunks):
                arr=[];labs=[]
                for _,q in chunk.iterrows():
                    vals=[]
                    for rep in REPS:
                        for c in CODECS:vals.append(row(layer,model=m,role=ro,representation=rep,block_size=64,codec=c,layer=q.layer).fit_50)
                    arr.append(vals);labs.append(brief_layer(q));manifest.append({'model':m,'role':ro,'layer':q.layer,'order':q.order,'page':idx+1,'label':labs[-1]})
                fig,ax=plt.subplots(figsize=(8,min(8.7,1.4+len(chunk)*.142)),layout='constrained');a=np.array(arr)
                ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
                for y in range(len(chunk)):
                    for x in range(6):ax.text(x,y,f'{a[y,x]:.0f}',ha='center',va='center',fontsize=8.1,color='white' if a[y,x]>65 else '#111')
                ax.set_yticks(range(len(labs)),labs,fontsize=8);ax.set_xticks(range(6),['FP32\nBDI','FP32\nFPC','INT16\nBDI','INT16\nFPC','INT8\nBDI','INT8\nFPC']);ax.xaxis.tick_top();ax.set_title(f'{NAMES[m]} / {RNAME[ro]} / fit ≤32 B at logical B=64 B\nLocations {preceding+1}-{preceding+len(chunk)} of {len(base)}; registration/parameter order',pad=14,fontsize=10)
                preceding+=len(chunk)
                stem=f'S10_layers_{m}_{ro}_{idx+1:02}';save(fig,stem);pages.append({'stem':stem,'model':m,'role':ro,'part':idx+1,'parts':len(chunks),'rows':len(chunk)})
    pd.DataFrame(manifest).to_csv(OUT/'tables/revision_full_layer_plot_index.csv',index=False)
    return pages

def supplementary_cdfs(hist,role):
    fig,axs=plt.subplots(3,3,figsize=(8,8),layout='constrained')
    for ax,m in zip(axs.flat,ORDER):
        for r in REPS:
            for c in CODECS:
                h=sub(hist,role=role,model=m,representation=r,block_size=64,codec=c).groupby('returned_bytes').block_count.sum().sort_index();ax.step(np.r_[0,h.index],np.r_[0,100*h.cumsum()/h.sum()],where='post',color=REP[r],ls='-' if c=='bdi' else '--',lw=1.3)
        ax.set_title(model_name(m),fontsize=9);axis(ax);ax.set_xlim(0,64);ax.set_xticks([0,32,64]);ax.set_yticks([0,50,100]);ax.tick_params(labelsize=8);ax.set_xlabel('Estimated capacity (B)',fontsize=8);ax.set_ylabel('Fit (%)',fontsize=8)
    rep_legend(fig);return save(fig,'S02_weight_model_cdfs' if role=='weights' else 'S03_output_model_cdfs')

def categories(modes,role):
    fig,axs=plt.subplots(2,1,figsize=(8,6.6),layout='constrained')
    for ax,c in zip(axs,CODECS):
        d=sub(modes,role=role,representation='int8',block_size=64,codec=c);p=d.pivot(index='model',columns='category',values='count').reindex(ORDER).fillna(0);p=p.div(p.sum(axis=1),axis=0)*100;a=p.to_numpy()
        ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for y in range(9):
            for x in range(len(p.columns)):ax.text(x,y,f'{a[y,x]:.1f}',ha='center',va='center',fontsize=8,color='white' if a[y,x]>65 else '#111')
        ax.set_xticks(range(len(p.columns)),[x.replace('base','b').replace('_delta','d').replace('repeat_','rep') for x in p.columns],rotation=25,ha='right',fontsize=8.5);ax.set_yticks(range(9),[model_name(m) for m in ORDER],fontsize=8.5);ax.set_title(c.upper()+(' selected mode / % of blocks' if c=='bdi' else ' source-pattern counter / % of 32-bit source words'))
    return save(fig,'S04_codec_categories_'+role)

def sample_variation(samples):
    fig,axs=plt.subplots(1,2,figsize=(8,6.6),layout='constrained')
    for j,(ax,c) in enumerate(zip(axs,CODECS)):
        data=[sub(samples,model=m,representation='int8',codec=c).saving_percent for m in ORDER]
        ax.boxplot(data,orientation='horizontal',whis=(0,100),showfliers=False,tick_labels=[model_name(m) for m in ORDER] if j==0 else ['']*9,patch_artist=True,boxprops={'facecolor':CC[c],'alpha':.4},medianprops={'color':'#222'});ax.invert_yaxis();ax.set_xlim(-1,65);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.grid(axis='x');ax.set_title(c.upper()+' / 100 inputs per model');ax.set_xlabel('Output byte saving per input (%)')
    return save(fig,'S05_activation_input_variability')

def smoke(smoke):
    fig,axs=plt.subplots(2,3,figsize=(8,6.4),layout='constrained')
    for i,ro in enumerate(ROLES):
        for j,r in enumerate(REPS):
            ax=axs[i,j];d=sub(smoke,data_role=ro,representation=r,logical_block_bytes=64,is_tail=False);assert len(d)
            for c in CODECS:
                g=sub(d,codec=c)
                for basis,ls in [('canonical_codec_bytes','-'),('serialized_stream_bytes','--')]:
                    h=g.groupby(basis).size().sort_index();ax.step(np.r_[0,h.index,75],np.r_[0,100*h.cumsum()/h.sum(),100],where='post',color=CC[c],ls=ls,lw=1.6)
            axis(ax);ax.set_xlim(0,75);ax.axvline(64,ls=':',color='#555',lw=.8);ax.set_xticks([0,32,64,71]);ax.set_title(f'{RNAME[ro]}\n{r.upper()} / n={len(d)//2} per codec',fontsize=9.5);ax.set_xlabel('Encoded capacity (B)',fontsize=9);ax.set_ylabel('Blocks that fit (%)',fontsize=9)
    fig.legend(handles=[Line2D([0],[0],color=CC[c],label=c.upper()) for c in CODECS]+[Line2D([0],[0],color='#222',ls=ls,label=l) for ls,l in [('-','Canonical, metadata included'),('--','Serialized with local frame')]],loc='outside upper center',ncol=2,frameon=False,fontsize=9)
    return save(fig,'S06_smoke_encoded_accounting')

def sensitivity(cdf):
    fig,axs=plt.subplots(1,2,figsize=(8,4.4),layout='constrained')
    for ax,ro in zip(axs,ROLES):
        for c in CODECS:
            d=sub(cdf,role=ro,representation='int8',block_size=64,codec=c)
            for col,ls in [('block_weighted_percent','-'),('model_balanced_percent','--')]:ax.step(d.capacity_bytes,d[col],where='post',color=CC[c],ls=ls,lw=1.8)
        axis(ax);ax.set_xlim(0,64);ax.set_xlabel('Estimated capacity (B)');ax.set_ylabel('Blocks that fit (%)');ax.set_title(RNAME[ro])
    fig.legend(handles=[Line2D([0],[0],color=CC[c],label=c.upper()) for c in CODECS]+[Line2D([0],[0],color='#222',ls=ls,label=l) for ls,l in [('-','Block weighted'),('--','Equal model weight')]],loc='outside upper center',ncol=2,frameon=False)
    return save(fig,'S01_aggregation_sensitivity')
