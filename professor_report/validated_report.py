"""Integrate measured follow-up experiments into the existing professor report."""
import base64,html,json,re,sys
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from revision_report import CSS,page,smalltable,document

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'professor_report';DATA=ROOT/'Results3/validated_20261014';FIG=OUT/'figures';TAB=DATA/'tables'
NAMES={'cct':'CCT','mobilenet_v4':'MobileNetV4','googlenet':'GoogLeNet','inception_v3':'Inception v3','convnextv2_nano':'ConvNeXtV2 Nano'}
COLORS={'bdi':'#345f88','fpc':'#af7939'}

def select(df,**kwargs):
    for k,v in kwargs.items():df=df[df[k]==v]
    return df
def read(name):return pd.read_csv(TAB/(name+'.csv'))
def save(fig,stem):
    fig.savefig(FIG/(stem+'.svg'),bbox_inches='tight',facecolor='white');fig.savefig(FIG/(stem+'.pdf'),bbox_inches='tight',facecolor='white');fig.savefig(FIG/(stem+'.png'),dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
    return stem
def figure(label,stem,title,caption):
    encoded=base64.b64encode((FIG/(stem+'.svg')).read_bytes()).decode()
    return f'<figure id="fig-{label}"><h3>Figure {label}. {html.escape(title)}</h3><img class="plot" alt="{html.escape(title)}" src="data:image/svg+xml;base64,{encoded}"><figcaption><b>Figure {label}.</b> {caption}</figcaption><span class="source">Evidence: Results3/validated_20261014/tables. <span class="exports"><a href="figures/{stem}.svg">SVG</a> / <a href="figures/{stem}.pdf">PDF</a></span></span></figure>'
def style():
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def clean_page(s):
    return re.sub(r'(<h2>)\d+\.\s*',r'\1',s)
def legacy_pages(path):
    text=path.read_text(encoding='utf-8')
    return re.findall(r'<section class="report-page[^>]*>.*?</section>',text,flags=re.S)
def physical_fig(hist):
    fig,axes=plt.subplots(2,2,figsize=(8,5.35),layout='constrained')
    for ax,key in zip(axes.flat,['mobilenet_v4','cct','googlenet','inception_v3']):
        for codec in COLORS:
            for acc,ls in [('packed','-'),('framed','--'),('fallback',':')]:
                q=select(hist,model=key,role='weights',representation='int8',policy='dynamic',logical_bytes=64,accounting=acc,population='complete_blocks',codec=codec).sort_values('encoded_bytes')
                ax.step(np.r_[0,q.encoded_bytes],np.r_[0,100*q['count'].cumsum()/q['count'].sum()],where='post',color=COLORS[codec],ls=ls,label=f'{codec.upper()} / {acc}')
        ax.axvline(32,color='#999',lw=.7);ax.axvline(64,color='#555',lw=.7);ax.set(xlim=(0,73),ylim=(0,101),title=NAMES[key],xlabel='Actual emitted bytes per block',ylabel='Complete blocks covered (%)')
        ax.yaxis.set_major_formatter(PercentFormatter(100));ax.set_xticks([0,16,32,48,64,71]);ax.tick_params(axis='x',labelrotation=45);ax.grid(axis='y',alpha=.25)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3)
    return save(fig,'V01_physical_distributions')
def widths_fig(physical):
    fig,axes=plt.subplots(2,2,figsize=(8,5.4),layout='constrained')
    zoommax=0.
    for j,key in enumerate(['mobilenet_v4','cct']):
        for rep,marker in [('fp32','o'),('int16','s'),('int8','^')]:
            for codec in COLORS:
                q=select(physical,model=key,role='weights',policy='dynamic',representation=rep,accounting='packed',population='complete_blocks',codec=codec).sort_values('logical_bytes')
                totals=select(physical,model=key,role='weights',policy='dynamic',representation=rep,accounting='packed',population='all_including_unpadded_tails',codec=codec).sort_values('logical_bytes')
                assert totals.source_bytes.nunique()==1
                label=f'{rep.upper()} / {codec.upper()}'
                axes[0,j].plot(totals.logical_bytes,totals.encoded_bytes/totals.source_bytes,marker=marker,color=COLORS[codec],ls={'fp32':':','int16':'--','int8':'-'}[rep],label=label)
                axes[1,j].plot(q.logical_bytes,q.fit_half,marker=marker,color=COLORS[codec],ls={'fp32':':','int16':'--','int8':'-'}[rep])
                zoommax=max(zoommax,float(q.fit_half.max()))
        for ax in axes[:,j]:ax.set_xscale('log',base=2);ax.set_xticks([16,32,64,128,256,512],labels=['16','32','64','128','256','512']);ax.set_xlabel('Codec logical block bytes');ax.grid(alpha=.2)
        axes[0,j].set(title=NAMES[key],ylabel='Total packed bytes / valid source bytes');axes[0,j].axhline(1,color='#888',lw=.7)
        axes[1,j].set(ylabel='Complete blocks fitting B/2 (%)');axes[1,j].yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    for ax in axes[1,:]:ax.set_ylim(0,max(.1,zoommax*1.25))
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3)
    return save(fig,'V02_extended_widths')
def accuracy_fig(acc,physical):
    fig,axes=plt.subplots(1,3,figsize=(8,3.8),layout='constrained')
    policies=['fp32','dynamic_w16','dynamic_w8','channel_w8','dynamic_wa16','dynamic_wa8','channel_wa8']
    labels=['FP32','W16','W8','C-W8','WA16','WA8','C-WA8']
    for ax,key in zip(axes,['googlenet','inception_v3','convnextv2_nano']):
        q=select(acc,model=key).set_index('policy').reindex(policies)
        ax.bar(np.arange(len(q)),q.accuracy_percent,color=['#777','#89a0b7','#345f88','#ad793d','#89a0b7','#345f88','#ad793d'])
        ax.errorbar(np.arange(len(q)),q.accuracy_percent,yerr=np.vstack([q.accuracy_percent-q.accuracy_ci95_low,q.accuracy_ci95_high-q.accuracy_percent]),fmt='none',ecolor='#333',capsize=2,lw=.7)
        for i,v in enumerate(q.accuracy_percent):ax.text(i,v+3,f'{v:.1f}',ha='center',fontsize=7)
        ax.set(title=NAMES[key],ylim=(0,100),ylabel='Top-1 accuracy (%)');ax.set_xticks(range(7),labels=labels,rotation=65);ax.grid(axis='y',alpha=.2);ax.yaxis.set_major_formatter(PercentFormatter(100))
    return save(fig,'V03_accuracy')
def spatial_fig():
    import pyarrow.parquet as pq
    fig,axes=plt.subplots(3,1,figsize=(8,6),layout='constrained');selections=[]
    for ax,key in zip(axes,['googlenet','inception_v3','convnextv2_nano']):
        path=DATA/'raw'/f'{key}_weights_int8_dynamic_64'/'blocks.parquet'
        df=pq.read_table(path,columns=['layer','layer_type','source_id','block_index','bdi_bytes','fpc_bytes','is_tail']).to_pandas();df=df[~df.is_tail]
        # Choose highest within-tensor fit-class variation with >=256 blocks.
        choices=df.groupby(['layer','layer_type']).bdi_bytes.agg(['size',lambda x:float((x<=32).mean())]);choices.columns=['n','p'];choices=choices[choices.n>=256]
        layer,kind=choices.assign(variation=choices.p*(1-choices.p)).variation.idxmax()
        q=df[df.layer==layer].sort_values('block_index').iloc[:1024]
        for codec in COLORS:ax.plot(q.block_index,q[codec+'_bytes'],color=COLORS[codec],lw=.8,label=codec.upper())
        ax.axhline(32,color='#555',ls='--',lw=.7,label='32 B');ax.axhline(64,color='#999',ls=':',lw=.7,label='64 B')
        ax.set(title=f'{NAMES[key]} / {layer} [{kind}] / first {len(q)} complete blocks',ylim=(0,69),ylabel='Packed bytes',xlabel='Consecutive tensor block index');ax.set_yticks([1,16,32,48,64]);selections.append((key,layer,len(q)))
    axes[0].legend(ncol=4,loc='upper right');return save(fig,'V04_spatial_maps'),selections
def stability_fig(stability,pred):
    fig,axes=plt.subplots(1,2,figsize=(8,4.4),layout='constrained');keys=['googlenet','inception_v3','convnextv2_nano'];records=[]
    for i,key in enumerate(keys):
        policy='fixed_train_calibration_latebn' if key=='inception_v3' else 'fixed_train_calibration'
        q=select(stability,model=key,representation='int8',codec='bdi',policy=policy,is_tail=False)
        if q.empty:continue
        values=[100*float(q.never_fit_32.mean()),100*float(q.switches_fit_class.mean()),100*float(q.always_fit_32.mean())]
        left=0
        for value,color,label in zip(values,['#999','#b1844d','#345f88'],['Never fit','Switch class','Always fit']):axes[0].barh(i,value,left=left,color=color,label=label if i==0 else None);left+=value
        records.append(dict(model=key,positions=len(q),never=values[0],switch=values[1],always=values[2],std=float(q.std_bytes.mean())))
        for method,color,offset in [('global','#aaa',-.24),('layer','#b1844d',0),('position','#345f88',.24)]:
            r=select(pred,model=key,representation='int8',codec='bdi',policy=policy,method=method)
            if not r.empty:axes[1].barh(i+offset,r.brier.iloc[0],height=.22,color=color,label=method if i==0 else None)
    for ax in axes:ax.set_yticks(range(len(keys)),labels=[NAMES[k] for k in keys]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    axes[0].set(xlim=(0,100),xlabel='Fixed complete-block positions (%)',title='100 inputs / INT8 / BDI / 64 B');axes[0].legend(ncol=1,loc='lower right');axes[0].xaxis.set_major_formatter(PercentFormatter(100))
    axes[1].set(xlabel='Held-out Brier score (lower is better)',title='Fit at 32 B / 60 inputs train, 40 test');axes[1].legend(loc='lower right')
    return save(fig,'V05_activation_stability'),records
def redundancy_fig(red,structures):
    fig,axes=plt.subplots(1,2,figsize=(8,4.2),layout='constrained');keys=['mobilenet_v4','cct','googlenet','inception_v3','convnextv2_nano']
    for j,(rep,offset) in enumerate([('fp32',-.2),('int8',.2)]):
        q=select(red,role='weights',policy='dynamic',representation=rep).set_index('model')
        vals=[q.loc[k,'duplicate_percent'] if k in q.index else np.nan for k in keys]
        axes[0].barh(np.arange(5)+offset,vals,height=.36,color=['#aaa','#345f88'][j],label=rep.upper())
    axes[0].set_yticks(range(5),labels=[NAMES[k] for k in keys]);axes[0].invert_yaxis();axes[0].set(xlim=(0,100),xlabel='Duplicate occurrences after first (%)',title='Exact redundancy / complete 64 B weights');axes[0].legend()
    for codec in COLORS:
        q=select(structures,role='weights',policy='dynamic',representation='int8',codec=codec,feature='exact_zero_percentage')
        bins=['(-0.001, 0.0]','(0.0, 25.0]','(25.0, 50.0]','(50.0, 75.0]','(75.0, 100.0]'];values=[]
        for b in bins:
            x=q[q.bin==b];values.append(float(np.average(x.fit_half_percent,weights=x.n)) if len(x) else np.nan)
        axes[1].plot(range(5),values,marker='o',color=COLORS[codec],label=codec.upper())
    axes[1].set_xticks(range(5),labels=['0','(0,25]','(25,50]','(50,75]','(75,100]'],rotation=35);axes[1].set(xlabel='Exact zero values per block (%)',ylabel='Blocks fitting 32 B (%)',ylim=(0,100),title='Pooled available INT8 weight blocks');axes[1].legend()
    for ax in axes:ax.grid(alpha=.2)
    return save(fig,'V06_redundancy_and_structure')
def layer_figures(layers):
    import pyarrow.parquet as pq
    pages=[]
    for key in ['mobilenet_v4','cct','googlenet','inception_v3','convnextv2_nano']:
        q=select(layers,model=key,role='weights',logical_bytes=64,policy='dynamic')
        directory=DATA/'raw'/f'{key}_weights_int8_dynamic_64'/'sources.parquet'
        indices=pq.read_table(directory,columns=['layer_index','layer','layer_type']).to_pandas().drop_duplicates().sort_values('layer_index')
        chunks=np.array_split(np.arange(len(indices)),max(1,int(np.ceil(len(indices)/50))))
        for part,positions in enumerate(chunks,1):
            start=int(positions[0]);ix=indices.iloc[positions];cols=[(r,c) for r in ['fp32','int16','int8'] for c in ['bdi','fpc'] if len(select(q,representation=r,codec=c))]
            data=np.array([[select(q,layer=l,representation=r,codec=c).fit_half.iloc[0] if len(select(q,layer=l,representation=r,codec=c)) else np.nan for r,c in cols] for l in ix.layer])
            fig,ax=plt.subplots(figsize=(8,max(6.6,len(ix)*.14+1.3)),layout='constrained');im=ax.imshow(data,aspect='auto',vmin=0,vmax=100,cmap='Blues')
            ax.set_yticks(range(len(ix)),labels=[f'{int(i):03} {l} [{t}]' for i,l,t in zip(ix.layer_index,ix.layer,ix.layer_type)],fontsize=7)
            ax.set_xticks(range(len(cols)),labels=[r.upper()+'\n'+c.upper() for r,c in cols]);ax.set_title(f'{NAMES[key]} / all recorded weights / locations {start+1}-{start+len(ix)} of {len(indices)}')
            for i in range(len(ix)):
                for j in range(len(cols)):ax.text(j,i,f'{data[i,j]:.0f}' if np.isfinite(data[i,j]) else 'tail',ha='center',va='center',color='white' if data[i,j]>55 else '#222',fontsize=7)
            fig.colorbar(im,ax=ax,label='Blocks fitting 32 B (%)');stem=save(fig,f'VS_layers_{key}_{part:02}')
            pages.append(page('Complete physical layer coverage',figure(f'VS-{key}-{part}',stem,NAMES[key]+' weight layers',f'Actual packed sizes, complete 64 B blocks, independent codecs. All recorded locations in this chunk are shown in parameter order, with layer types. A cell marked tail has no complete block in that representation, rather than zero coverage; its unpadded results remain in raw data. Available representations are labeled; the anomaly-priority models have INT8 plus any separately completed configurations. Values round to whole percentages; exact counts, P99/MAX, sparsity, entropy and repeated words are in layers.csv. No physical adjacency or execution order is implied.'),'VALIDATED LAYER ATLAS'))
    return pages

def build():
    style();physical=read('physical_sizes');hist=read('physical_histograms');acc=read('accuracy');scope=read('experiment_scope');layers=read('layers');worst=read('worst_blocks');red=read('redundancy');stable=read('activation_stability');pred=read('prediction');spatial=read('spatial');groups=read('adjacent_groups')
    figures=[physical_fig(hist),widths_fig(physical),accuracy_fig(acc,physical)];mapstem,selections=spatial_fig();stablestem,stablerecords=stability_fig(stable,pred);redstem=redundancy_fig(red,read('structural_bins'))
    def ps(key,rep='int8',codec='bdi',policy='dynamic',acc='packed'):
        return select(physical,model=key,role='weights',representation=rep,codec=codec,policy=policy,accounting=acc,logical_bytes=64,population='complete_blocks').iloc[0]
    executive=[]
    for codec in COLORS:
        q=select(physical,role='weights',representation='int8',policy='dynamic',codec=codec,accounting='packed',logical_bytes=64,population='complete_blocks')
        executive.append([codec.upper(),len(q),int(q.n.sum()),f'{np.average(q.compress_percent,weights=q.n):.2f}',f'{q.compress_percent.mean():.2f}',f'{np.average(q.fit_half,weights=q.n):.2f}',f'{q.fit_half.mean():.2f}',f'{100*(1-q.encoded_bytes.sum()/q.source_bytes.sum()):.2f}'])
    intro='<p class="kicker">DNN MEMORY COMPRESSION / VALIDATED FOLLOW-UP / 14 OCTOBER 2026</p><h1>How much compresses,<br>where, and at what cost?</h1><p class="subtitle">Actual decodable streams / executable quantization simulations / spatial and input-dependent structure</p>'
    intro+=smalltable(['Codec','Models','Blocks','Compress % weighted','balanced','Half-fit % weighted','balanced','Byte saving %'],executive,'Complete INT8 64 B weights in five models: CCT, MobileNetV4, GoogLeNet, Inception v3 and ConvNeXtV2 Nano. Weighted percentages pool block counts; balanced percentages average five per-model percentages. Independent codecs; no best-of-codec oracle. Packed mode/prefix/selector/alignment bytes are included; tensor-directory metadata is external.')
    intro+='<div class="accounting"><b>Three evidence populations.</b> New packed and F1/B1 framed streams are emitted and decoded, with expansion retained. The earlier nine-model study remains a separately labeled capped estimate. The older normalized-v2 smoke remains separately scoped. BDI v3 fixes explicit-base selection; these implementations are not interchangeable. Optional fallback is a distinct emitted one-byte envelope.</div>'
    intro+=smalltable(['Experiment','Complete coverage','Scope'],[['Weight width sweep','MobileNetV4 + CCT','FP32/INT16/INT8; 16/32/64/128/256/512 B; every selected weight'],['Artifact comparison','GoogLeNet, Inception, ConvNeXt','Complete INT8 64 B weights; explicit per-channel alternative'],['Accuracy','3 anomaly/comparison models','1,000 same test images; 7 forward policies; 128 training calibration images'],['Activation stability','4 models / 100 same test inputs','Complete selected small outputs; separate named Inception late BN tensor']],'<b>Accuracy scope.</b> All quantized forward operators run in floating point with quantized/dequantized weights and, where stated, quantized outputs. Native integer kernels, latency, energy and full-test quantized accuracy have not been measured. Activation compression traces are FP32-forward captures with frozen calibration, not traces from these quantized forward policies.')
    intro+='<p>The new experiments retain every block identity and source byte stream. Summary tables exclude partial configurations and separate unpadded tails from full blocks. The complete original report is versioned, its strongest comparisons remain below, and exhaustive results are supplemental.</p>'
    intro+=f'<p><b>Baseline quality matters.</b> ConvNeXtV2 scores {select(acc,model="convnextv2_nano",policy="fp32").accuracy_percent.iloc[0]:.1f}% FP32 on the same 1,000-image subset. Its checkpoint and training provenance need verification before interpreting small quantization differences as useful accuracy preservation.</p>'
    full_acc=read('accuracy_full_fp32') if (TAB/'accuracy_full_fp32.csv').exists() else pd.DataFrame()
    if len(full_acc)==3:
        intro+=smalltable(['FP32 complete test split','Images','Correct','Top-1 %'],[[NAMES[r.model],int(r.n),int(r.correct),f'{r.accuracy_percent:.2f}'] for _,r in full_acc.iterrows()], 'Separate full-test baseline check. These 10,000-image scores are not paired with the 1,000-image quantized results. Same checkpoint hashes and preprocessing.')
    main=['<section class="report-page setup">'+intro+'</section>']
    g=ps('googlenet');inc=ps('inception_v3');cn=ps('convnextv2_nano');mob=ps('mobilenet_v4')
    body=figure('V1',figures[0],'Physical capacity depends on the emitted format','Complete INT8 weights at B=64 B. Solid curves use actual packed canonical streams; dashed curves use the independently decoded F1/B1 frame with source length; dotted curves add an explicit one-byte optional raw-fallback flag to packed or raw bytes. CDFs are empirical counts without interpolation. Each model/codec has its own complete-block population. Tails are excluded. These are new codec implementations, not a metadata adjustment to capped legacy estimates.')
    rows=[]
    replay=read('legacy_same_source')
    for key in ['mobilenet_v4','cct','googlenet','inception_v3','convnextv2_nano']:
        r=ps(key);fr=ps(key,acc='framed');lg=select(replay,model=key,codec='bdi',policy='dynamic').iloc[0];rows.append([NAMES[key],f'{lg.legacy_half_fit_percent:.2f}',f'{r.fit_half:.2f}',f'{r.expansion_percent:.2f}',int(r.p50),int(r.p99),int(r.p100),int(fr.p100)])
    body+=smalltable(['Model / BDI','Legacy half %','Packed half %','Expand %','P50','P99','MAX packed','MAX framed'],rows,'Source block=64 B. Legacy estimators were replayed unchanged on these exact same complete sources; their capped returns remain estimates. RAW physical mode includes metadata. All worst-case ties and exact identities, including source SHA-256, tensor, input ID and byte offset, are exported in worst_blocks.csv.')
    body+=f'<p>Inception INT8 weights fit 32 B under BDI for {inc.fit_half:.2f}% of complete blocks, versus {cn.fit_half:.2f}% in ConvNeXt. GoogLeNet expands on {g.expansion_percent:.2f}% of packed BDI blocks. RAW full blocks reach 65 B packed and 71 B framed; expansion reflects explicit format overhead rather than an arbitrary uncapped pattern candidate.</p>'
    rf=select(replay,model='inception_v3',codec='fpc',policy='dynamic').iloc[0]
    body+=f'<p>For the same {int(rf.n):,} Inception sources, legacy FPC returns {int(rf.legacy_bytes):,} estimated B versus {int(rf.packed_bytes):,} emitted B in the new codec. This improvement comes from implementation differences, including zero-run encoding, and cannot be reconstructed by adding metadata to the legacy returns.</p>'
    main.append(page('How do real streams change capacity requirements?',body,'ACTUAL EMITTED BYTES'))
    body=figure('V2',figures[1],'Larger codec blocks and grouped blocks answer different questions','Complete weights of MobileNetV4 and CCT in all three representations. Each width repartitions every tensor independently from offset zero. Top: total actual packed bytes / total valid represented bytes, including unpadded tails and mode/prefix/selector/alignment; the same source population is used at every width. Bottom: complete-block half-fit coverage with a shared zoomed percent scale; tail exclusion affects this population when small normalization tensors become tails. Symbol/line style denotes representation and color denotes codec. This is a codec-width experiment, not a bank or SLC/MLC design.')
    widthrows=[]
    for key in ['mobilenet_v4','cct']:
        for codec in COLORS:
            q=select(physical,model=key,role='weights',representation='int8',policy='dynamic',codec=codec,accounting='packed',population='complete_blocks').sort_values('logical_bytes')
            a=q.iloc[0];b=q.iloc[-1]
            allq=select(physical,model=key,role='weights',representation='int8',policy='dynamic',codec=codec,accounting='packed',population='all_including_unpadded_tails').sort_values('logical_bytes')
            aa0=allq.iloc[0];bb0=allq.iloc[-1];widthrows.append([NAMES[key],codec.upper(),f'{aa0.encoded_bytes/aa0.source_bytes:.3f}',f'{bb0.encoded_bytes/bb0.source_bytes:.3f}',f'{a.fit_half:.2f}',f'{b.fit_half:.2f}'])
    body+=smalltable(['Model','Codec','Total ratio 16 B','512 B','Half-fit 16 %','512 %'],widthrows)
    q=select(groups,model='googlenet',role='weights',representation='int8',policy='dynamic',codec='bdi',group_blocks=4)
    pooled=np.average(q.half_fit_percent,weights=q.groups)
    body+=f'<p>For GoogLeNet INT8, {int(q.groups.sum()):,} groups of four adjacent independently compressed 64 B blocks fit 128 B for {pooled:.2f}% of groups. This sums four actual streams and their four headers; it does not recompress a 256 B source. Grouping stays inside a tensor and excludes the final incomplete group; group percentiles and exact counts are exported separately.</p>'
    main.append(page('Do larger blocks improve storage efficiency?',body,'16 TO 512 B / ADJACENT GROUPS'))
    body=figure('V3',figures[2],'Test quantization in the forward pass','Top-1 accuracy on the same 1,000 CIFAR-10 test IDs, seed 0, identical preprocessing. Bars: FP32; per-tensor dynamic W16/W8; per-channel Conv/Linear W8 preserving 1-D normalization weights in FP32 (C-W8); and the corresponding weight+activation output fake-quantized policies (WA). Calibration maxima come from 128 separate training images and are frozen. Error bars are Wilson 95% binomial intervals, not confidence intervals on paired differences. Paired changed-prediction counts and exact tests are exported. Operators remain floating point; these are executable quantization simulations.')
    accuracyrows=[]
    for key in ['googlenet','inception_v3','convnextv2_nano']:
        for policy,weightpolicy in [('fp32',None),('dynamic_w8','dynamic'),('channel_w8','channel'),('dynamic_wa8','dynamic')]:
            r=select(acc,model=key,policy=policy).iloc[0]
            footprint='—'
            if weightpolicy:
                rep='int16' if policy.endswith('16') else 'int8';q=select(physical,model=key,role='weights',representation=rep,policy=weightpolicy,codec='bdi',accounting='packed',population='all_including_unpadded_tails',logical_bytes=64)
                if not q.empty:footprint=f'{q.encoded_plus_scale_directory_bytes.iloc[0]/2**20:.3f}'
            accuracyrows.append([NAMES[key],policy,f'{r.accuracy_percent:.1f}',f'{r.accuracy_drop_pp:+.1f}','—' if pd.isna(r.weight_zero_percent) else f'{r.weight_zero_percent:.2f}',footprint])
    body+=smalltable(['Model','Forward policy','Top-1 %','Drop pp','W zeros %','BDI W MiB'],accuracyrows,'Footprint is actual packed weights plus 8 bytes per stored delta, including unpadded tails. Channel policy includes FP32 1-D normalization weights. Biases, buffers, shape/offset directory, operator state and runtime activations are outside this weight-only footprint. Dash means that physical configuration was not completed, not zero storage.')
    aa=select(acc,model='googlenet',policy='dynamic_wa8').iloc[0]
    body+=f'<p>GoogLeNet changes from {select(acc,model="googlenet",policy="fp32").accuracy_percent.iloc[0]:.1f}% FP32 to {aa.accuracy_percent:.1f}% under dynamic WA8 on this subset. Per-channel W8 reduces its weight zero fraction from {select(acc,model="googlenet",policy="dynamic_w8").weight_zero_percent.iloc[0]:.2f}% to {select(acc,model="googlenet",policy="channel_w8").weight_zero_percent.iloc[0]:.2f}%. Quantizer choice materially changes sparsity; small accuracy differences on 1,000 images do not establish full-test noninferiority.</p>'
    main.append(page('Does the quantization benefit survive inference?',body,'ACCURACY / SPARSITY / WEIGHT FOOTPRINT'))
    body=figure('V4',mapstem,'Where do compression classes change inside a tensor?','INT8 weights, 64 B, actual packed BDI/FPC bytes. Each model uses the tensor with greatest p(1−p) for BDI half-fit among tensors with at least 256 complete blocks. Plot shows its first 1,024 blocks, or all if shorter. This deterministic selection highlights variation; it is not an unbiased model sample. Dashed 32 B and dotted 64 B guides separate half-capacity fit and source width. Byte offset=64×block index in contiguous C-order tensor layout, not a physical address.')
    maprows=[]
    for key,layer,n in selections:
        q=select(spatial,model=key,role='weights',representation='int8',policy='dynamic',codec='bdi',layer=layer).iloc[0]
        maprows.append([NAMES[key],f'{q.fit_percent:.2f}','—' if pd.isna(q.fit_stay_percent) else f'{q.fit_stay_percent:.2f}',int(q.fit_run_max),int(q.nonfit_run_max)])
    body+=smalltable(['Selected tensor','Fit %','P(next fits | fits) %','Longest fit run','Longest nonfit run'],maprows,'Statistics cover the entire selected tensor, not only the displayed prefix. Run lengths and all four transition counts are exported for every complete tensor/input. Compare conditional next-fit probability with within-tensor fit percentage to assess local clustering.')
    for key in ['inception_v3']:
        q=select(pred,model=key,role='weights',representation='int8',policy='dynamic',codec='bdi').set_index('method')
        body+=f'<p>In Inception weights, the Brier score for predicting half-fit falls from {q.loc["global","brier"]:.4f} with one model-wide probability to {q.loc["layer","brier"]:.4f} using layer probabilities and {q.loc["region_1024","brier"]:.4f} using 1,024-block regions. Every fifth block is held out; this tests interpolation in the same tensors, not generalization to new models or checkpoints. No memory-policy performance is measured.</p>'
    main.append(page('Are compressible blocks spatially clustered?',body,'TENSOR POSITIONS / RUNS / HELD-OUT INTERPOLATION'))
    body=figure('V5',stablestem,'Fixed positions behave differently from aggregate inputs','Complete 64 B INT8 positions under BDI, 100 shared test inputs. Left: never/sometimes/always fit 32 B at the same tensor invocation and block index. Right: fit-probability prediction on 40 held-out input IDs using model-wide, layer or fixed-position means from 60 IDs. Brier score measures probabilistic error. Inception uses one complete named late BN output plus classifier tails; tails are excluded from this graph and separately recorded. All representations use FP32-forward captures and frozen training calibration, not quantized-network activation traces.')
    body+=smalltable(['Model','Positions','Always %','Switch %','Never %','Mean std B'],[[NAMES[r['model']],r['positions'],f'{r["always"]:.2f}',f'{r["switch"]:.2f}',f'{r["never"]:.2f}',f'{r["std"]:.2f}'] for r in stablerecords],'Each row has 100 observations per complete position. activation_stability.csv includes per-position mean/std, P95/P99/MAX, fit probabilities at 16/32/64 B and tail labels.')
    body+='<p>Always-fit positions are candidates for testing a fixed capacity; positions that change class require overflow handling in any future design. The held-out comparison quantifies whether knowing a position adds information beyond knowing its layer. Tensor selection and FP32-forward provenance limit these conclusions to the measured locations.</p>'
    main.append(page('Does a block location retain its compressibility?',body,'STABILITY AT THE SAME POSITION'))
    body=figure('V6',redstem,'Separate exact redundancy from codec opportunities','Left: repeated complete 64 B weight blocks after their first occurrence, byte-for-byte verified within each model. FP32 is shown only where that complete physical study exists; missing bars are unavailable, not zero. Right: block-count-weighted half-capacity coverage in exact-zero-value bins across available complete INT8 weights. Zeros refer to represented values. Duplicate recognition and bounded adjacent Hamming/XOR similarity do not change BDI/FPC output or imply achieved deduplication savings.')
    rr=select(red,model='inception_v3',role='weights',representation='int8',policy='dynamic').iloc[0]
    nr=select(read('near_duplicates'),model='inception_v3',role='weights',representation='int8',policy='dynamic').iloc[0]
    body+=f'<p>Inception INT8 weights contain {rr.all_zero_percent:.2f}% all-zero complete blocks and {rr.duplicate_percent:.2f}% duplicate occurrences after first appearances. Across-layer repeated signatures contribute {int(rr.cross_layer_extra_duplicate_signatures):,} extra layer-local unique entries beyond model-global uniqueness. Among {int(nr.pairs):,} bounded adjacent comparisons, {nr.at_most_5pct_bit_difference_percent:.2f}% differ in at most 5% of bits; this is approximate similarity, not exact redundancy or a compression result.</p>'
    body+='<p>Unique values, entropy, repeated 32-bit words, integer deltas and selected codec modes are exported per block or layer. These statistics describe why a codec succeeds on this represented data. They are neither estimates of information-theoretic incompressibility nor evidence that a reference-based compressor would be efficient.</p>'
    main.append(page('Why do blocks compress, and what repeats?',body,'EXACT BYTES / STRUCTURAL ASSOCIATIONS'))
    old=legacy_pages(OUT/'versions/2026-10-14_before_experiments/report_professor.html')
    # Retain the strongest legacy figures without printing the entire old report twice.
    keep=[2,3,4,5,6,8,9]
    for i in keep:
        section=clean_page(old[i]);section=section.replace('<p class="kicker">','<p class="kicker">LEGACY CAPPED ESTIMATES / ')
        main.append(section)
    findings='<h3>Measured answers and next experiments</h3>'
    findings+=f'<ul><li><b>Incompressibility depends on representation and codec.</b> Inception INT8 BDI half-fit is {inc.fit_half:.2f}%, versus {cn.fit_half:.2f}% for ConvNeXt in these provided checkpoints. Raw-sized estimates are not an information-theoretic limit.</li><li><b>Quantization changes the structure.</b> Inception weight sparsity changes from 77.42% under dynamic W8 to 26.77% under channel W8 with FP32 normalization weights. Subset accuracy changes from 93.6% to 93.9%; this small difference does not establish full-test noninferiority.</li><li><b>Layer knowledge predicts much of the variation.</b> Inception weight half-fit Brier falls from 0.2347 globally to 0.0926 by layer and 0.0918 by region under the same-tensor held-out split.</li><li><b>Compression classes can cluster.</b> In the plotted GoogLeNet tensor, half-fit is 49.61%, while P(next fits | fits) is 80.71%. This is measured tensor-local clustering, not physical memory adjacency.</li><li><b>Stability is location dependent.</b> GoogLeNet has 49.67% always-half-fit positions and 23.68% switching; the selected Inception BN output has only 3.06% always-fit and 94.22% switching across 100 inputs.</li><li><b>Larger blocks amortize overhead.</b> The complete small-model sweeps compare total packed bytes on the same valid source population. Half-fit remains rare and excludes increasingly many small-tensor tails; group capacity is a separate sum of independent streams.</li><li><b>Worst cases include metadata.</b> RAW full 64 B blocks reach 65 B packed and 71 B framed. Exact source locations and all tied worst counts are available.</li><li><b>Policies remain future experiments.</b> Layer and position probabilities motivate allocation/overflow trace tests. No storage-reference codec, memory-policy performance or energy improvement has been demonstrated.</li></ul>'
    findings+='<h3>Coverage still missing</h3><p>Complete physical sweeps for all nine models, all hooked activations and all six widths remain unfinished. Quantized forward accuracy uses 1,000 test images; separate FP32 baselines cover the full test split. Native integer kernels, accuracy after training-aware quantization, compressed execution, lifetime/traffic traces and architecture experiments are not evaluated. Interrupted extra GoogLeNet FP32 files are preserved and excluded. See methodology.md and findings.md for exact completed populations and follow-up commands.</p><nav><a href="methodology.md">Methodology</a><a href="findings.md">Findings</a><a href="report_professor_supplement.html">Supplement</a><a href="README.md">Reproduction</a></nav>'
    main.append(page('What can these observations support?',findings,'RESEARCH FINDINGS / MEASURED LIMITS'))
    supplement=[page('Experimental scope and exact worst blocks',smalltable(['Model','Role','Rep.','Policy','B','Blocks'],[[NAMES.get(r.model,r.model),r.role,r.representation,r.policy.replace('fixed_train_calibration','cal'),int(r.logical_bytes),int(r.blocks)] for _,r in scope.iterrows()], 'Complete shards only. Tensor directories retain source bytes and exact identities; raw stream tables are canonical evidence. Full identities are CSV, not tiny printed rows.'),'VALIDATED EXPERIMENT INDEX')]
    # Scope table spans >1 page; split into bounded chunks.
    supplement=[]
    for positions in np.array_split(np.arange(len(scope)),max(1,int(np.ceil(len(scope)/30)))):
        chunk=scope.iloc[positions]
        supplement.append(page('Completed experimental populations',smalltable(['Model','Role','Rep.','Policy','B','Blocks'],[[NAMES.get(r.model,r.model),r.role,r.representation,r.policy.replace('fixed_train_calibration','cal'),int(r.logical_bytes),int(r.blocks)] for _,r in chunk.iterrows()], 'Only complete manifests are included. All-block, tail and complete-block populations are separate. Source dictionaries retain source bytes; each block stores actual emitted packed/framed/fallback bytes. Codec implementation IDs and hashes are in manifests.'),'VALIDATED EXPERIMENT INDEX'))
    supplement+=layer_figures(layers)
    wt=select(worst,role='weights',representation='int8',policy='dynamic',accounting='packed',population='complete_blocks').sort_values(['model','logical_bytes','codec'])
    supplement.append(page('Exact worst-case block locations',smalltable(['Model','Codec','B','MAX','Tensor','Block','Offset B','Ties'],[[NAMES[r.model],r.codec.upper(),int(r.logical_bytes),int(r.max_bytes),r.tensor,int(r.block_index),int(r.byte_offset),int(r.n_tied_worst)] for _,r in wt.iterrows()], 'Shown: INT8 dynamic weights, complete blocks, packed bytes. B is logical source width. Deterministic first identity among all MAX ties. Other representations, activation input IDs, tails, framed/fallback results and source hashes are exported in worst_blocks.csv. Selected sources were reconstructed and independently decoded in verification.'),'WORST CASE / EXACT SOURCE IDENTITY'))
    for i,section in enumerate(old):
        if i not in keep:supplement.append(clean_page(section).replace('<p class="kicker">','<p class="kicker">LEGACY CAPPED ESTIMATES / '))
    for s in legacy_pages(OUT/'versions/2026-10-14_before_experiments/report_professor_supplement.html'):
        prefix='SEPARATE NORMALIZED-V2 SMOKE / ' if 'Figure S6.' in s else 'LEGACY CAPPED ESTIMATES / '
        s=clean_page(s).replace('<p class="kicker">','<p class="kicker">'+prefix)
        s=s.replace('Main-study results remain capped footprint estimates','Original nine-model study results remain capped footprint estimates')
        supplement.append(s)
    (OUT/'report_professor.html').write_text(document('DNN block compressibility: physical validation and research findings',main),encoding='utf-8')
    (OUT/'report_professor_supplement.html').write_text(document('DNN compression: complete experimental supplement',supplement),encoding='utf-8')
    (OUT/'qa/validated_page_manifest.json').write_text(json.dumps(dict(main_sections=len(main),supplement_sections=len(supplement),new_figures=6),indent=2))
    # Navigation references, not duplicated raw measurements.
    (OUT/'raw').mkdir(exist_ok=True)
    (OUT/'raw/canonical_data.json').write_text(json.dumps(dict(validated=str(DATA.resolve()),legacy=str(ROOT/'Results/bdi_fpc'),smoke=str(ROOT/'Results2/phase1_smoke_v2'),no_populations_combined=True),indent=2))
    for p in TAB.glob('*.csv'):(OUT/'tables'/('validated_'+p.name)).write_bytes(p.read_bytes())
    print('Built report',len(main),'main sections,',len(supplement),'supplement sections')

if __name__=='__main__':build()
