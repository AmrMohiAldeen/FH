"""Exact emitted-size CDFs for INT8 per-tensor weights across all nine models.

Read existing saved stream lengths only; no encoding or forward execution.
"""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
SWEEP=ROOT/'Results3/weight_widths_all_models_20261019'
NAMES={'cct':'CCT','convnextv2_nano':'ConvNeXtV2 Nano','densenet121':'DenseNet121',
       'googlenet':'GoogLeNet','inception_v3':'Inception v3','mobilenet_v2':'MobileNetV2',
       'mobilenet_v4':'MobileNetV4','resnet18':'ResNet18','vgg16_bn':'VGG16-BN'}
COLORS={'bdi':'#345f88','fpc':'#b1844d'}
FORMATS={'packed':('_bytes','-'),'framed':('_framed_bytes','--'),'fallback':('_fallback_bytes',':')}

def output_paths(widths):
    suffix='_'.join(map(str,widths))
    hist=OUT/f'tables/physical_capacity_histograms_{suffix}.csv'
    validation=OUT/('qa/capacity_cdf_validation.json' if tuple(widths)==(256,512) else f'qa/capacity_cdf_validation_{suffix}.json')
    return suffix,hist,validation

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def extract(widths,hist_file,validation_file):
    """Hash all source partitions and reconcile histograms with published totals."""
    plan=read_json(SWEEP/'plan.json')
    status=read_json(SWEEP/'status.json')
    assert status['status']=='complete'
    assert read_json(SWEEP/'verification.json')['status']=='passed'
    published=pd.read_csv(SWEEP/'tables/physical_sizes.csv')
    inputs={str((SWEEP/'plan.json').relative_to(ROOT)):sha(SWEEP/'plan.json'),
            str((SWEEP/'tables/physical_sizes.csv').relative_to(ROOT)):sha(SWEEP/'tables/physical_sizes.csv')}
    rows=[];checks=[];configurations=0
    for item in plan['items']:
        if item['representation']!='int8' or item['policy']!='dynamic' or item['logical_bytes'] not in widths:continue
        width=item['logical_bytes'];key=item['model'];configurations+=1
        marker=Path(item.get('reuse_manifest',SWEEP/'raw'/item['key']/'manifest.json'))
        if 'reuse_manifest_sha256' in item:assert sha(marker)==item['reuse_manifest_sha256']
        manifest=read_json(marker)
        assert manifest['status']=='complete'
        inputs[str(marker.relative_to(ROOT))]=sha(marker)
        if manifest.get('storage')=='partitioned-parquet-v1':
            files=[(marker.parent/'parts'/p['file'],p['sha256']) for p in manifest['partitions']]
        else:files=[(marker.parent/'blocks.parquet',manifest['blocks_sha256'])]
        counters={(codec,fmt):Counter() for codec in COLORS for fmt in FORMATS}
        count=0;source_bytes=0;tails=0
        columns=['is_tail','valid_bytes']+[codec+suffix for codec in COLORS for suffix,_ in FORMATS.values()]
        for path,expected in files:
            digest=sha(path)
            if digest!=expected:raise ValueError('Saved partition changed: '+str(path))
            inputs[str(path.relative_to(ROOT))]=digest
            for batch in pq.ParquetFile(path).iter_batches(columns=columns,batch_size=65536):
                data=batch.to_pandas();tails+=int(data.is_tail.sum());data=data[~data.is_tail]
                count+=len(data);source_bytes+=int(data.valid_bytes.sum())
                assert (data.valid_bytes==width).all()
                for (codec,fmt),hist in counters.items():
                    suffix,_=FORMATS[fmt]
                    values,counts=np.unique(data[codec+suffix].to_numpy(),return_counts=True)
                    hist.update({int(v):int(n) for v,n in zip(values,counts)})
        assert count>0 and source_bytes==count*width
        for (codec,fmt),hist in counters.items():
            q=published[(published.model==key)&(published.representation=='int8')&
                        (published.policy=='dynamic')&(published.logical_bytes==width)&
                        (published.population=='complete_blocks')&(published.codec==codec)&
                        (published.accounting==fmt)]
            assert len(q)==1
            reference=q.iloc[0];encoded=sum(v*n for v,n in hist.items())
            half=100*sum(n for v,n in hist.items() if v<=width/2)/count
            full=100*sum(n for v,n in hist.items() if v<=width)/count
            assert sum(hist.values())==count==int(reference.n)
            assert encoded==int(reference.encoded_bytes)
            assert abs(half-reference.fit_half)<1e-9
            max_size=max(hist)
            assert max_size==int(reference.p100)
            cumulative=0
            for size,n in sorted(hist.items()):
                cumulative+=n
                rows.append(dict(model=key,logical_bytes=width,representation='int8',policy='dynamic',
                    codec=codec,accounting=fmt,encoded_bytes=size,count=n,cumulative_count=cumulative,
                    total_complete_blocks=count,cdf_percent=100*cumulative/count))
            assert cumulative==count
            checks.append(dict(model=key,logical_bytes=width,codec=codec,accounting=fmt,
                complete_blocks=count,excluded_tails=tails,encoded_total=encoded,
                fit_half_percent=half,fit_full_percent=full,max_emitted_bytes=max_size))
        print('Read saved lengths:',key,width,'complete blocks',count,flush=True)
    assert configurations==9*len(widths) and len(checks)==54*len(widths)
    pd.DataFrame(rows).to_csv(hist_file,index=False)
    suffix='_'.join(map(str,widths))
    pd.DataFrame(checks).to_csv(OUT/f'tables/capacity_coverage_{suffix}.csv',index=False)
    result=dict(status='passed',configurations=configurations,curves=len(checks),
                source_files=inputs,histogram_sha256=sha(hist_file),widths=list(widths),
                population='Complete INT8 per-tensor dynamic weight blocks only; tails/scales/external directories excluded',
                checks='Saved partition hashes; full block lengths; exact populations, encoded totals, half-fit and maxima against published physical_sizes.csv; ECDF ends at 100%',
                new_codec_calls=0,new_forward_calls=0,rows=checks)
    validation_file.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return pd.DataFrame(rows),result

def plot_panel(ax,data,key,width):
    selected=data[(data.model==key)&(data.logical_bytes==width)]
    for codec,color in COLORS.items():
        for fmt,(_,style) in FORMATS.items():
            q=selected[(selected.codec==codec)&(selected.accounting==fmt)].sort_values('encoded_bytes')
            assert len(q)>0 and abs(q.cdf_percent.iloc[-1]-100)<1e-12
            ax.step(np.r_[0,q.encoded_bytes],np.r_[0,q.cdf_percent],where='post',
                    color=color,ls=style,lw=1.35,label=f'{codec.upper()} / {fmt}')
    n=int(selected.total_complete_blocks.iloc[0])
    ax.axvline(width/2,color='#a2a2a2',lw=.7,alpha=.8)
    ax.axvline(width,color='#777777',lw=.7,alpha=.8)
    ax.set(title=f'{NAMES[key]} (n = {n:,})',xlim=(0,width+max(10,.04*width)),ylim=(0,101),
           xlabel='Actual emitted bytes per block',ylabel='Complete blocks covered (%)')
    ax.set_xticks([0,width/4,width/2,3*width/4,width])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.grid(axis='y',alpha=.22)

def style():
    plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.titlesize':11,
        'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})

def generate(widths=(256,512)):
    widths=tuple(sorted(widths))
    if len(widths)!=2 or len(set(widths))!=2 or any(w not in (64,128,256,512) for w in widths):
        raise ValueError('Choose two distinct widths from 64, 128, 256, 512')
    suffix,hist_file,validation_file=output_paths(widths)
    for p in [OUT/'figures',OUT/'tables',OUT/'qa']:p.mkdir(exist_ok=True)
    if hist_file.exists() and validation_file.exists():
        result=read_json(validation_file)
        # Cache only the exact verified original artifacts and histograms.
        assert result['status']=='passed' and sha(hist_file)==result['histogram_sha256']
        for path,digest in result['source_files'].items():
            if sha(ROOT/path)!=digest:raise ValueError('Source changed: '+path)
        data=pd.read_csv(hist_file)
        assert sorted(data.logical_bytes.unique())==list(widths)
    else:data,result=extract(widths,hist_file,validation_file)
    style();keys=list(NAMES)
    with PdfPages(OUT/f'physical_capacity_cdf_{suffix}_all_models.pdf',metadata={
        'Title':f'Physical capacity CDFs: all nine models, B={widths[0]} and B={widths[1]}',
        'Subject':'Actual saved INT8 dynamic packed/framed/fallback weight streams'}) as pdf:
        for width in widths:
            fig,axes=plt.subplots(3,3,figsize=(14.4,11.2))
            fig.subplots_adjust(left=.065,right=.985,top=.86,bottom=.12,hspace=.56,wspace=.28)
            for ax,key in zip(axes.flat,keys):plot_panel(ax,data,key,width)
            fig.suptitle(f'Physical capacity depends on the emitted format | B = {width} bytes',fontsize=18,y=.975)
            fig.text(.5,.942,'All nine saved checkpoints | INT8 per-tensor dynamic weights | exact empirical CDFs of complete blocks',ha='center',fontsize=11)
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.925),ncol=3,frameon=False,fontsize=10)
            fig.text(.065,.055,f'RAW full blocks: {width+1} B packed, {width+7} B framed. Fallback = 1 flag byte + min(raw, packed), RAW on ties. Gray guides: B/2 and B.\n'
                     'Each curve counts all complete blocks once; tails, saved quantization scales and external directories are excluded.\n'
                     'Source: verified saved stream lengths from Results3/weight_widths_all_models_20261019 and its referenced completed configurations.',fontsize=9,va='top',linespacing=1.55)
            stem=f'physical_capacity_cdf_B{width}_all_models'
            fig.savefig(OUT/'figures'/(stem+'.svg'))
            fig.savefig(OUT/'figures'/(stem+'.png'),dpi=180)
            pdf.savefig(fig);plt.close(fig)
            # Three readable report pages per width, preserving the same six curves.
            for start in range(0,9,3):
                fig,axes=plt.subplots(3,1,figsize=(8,6.5),layout='constrained')
                for ax,key in zip(axes,keys[start:start+3]):plot_panel(ax,data,key,width)
                fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,fontsize=9)
                stem=f'physical_capacity_cdf_B{width}_group{start//3+1}'
                fig.savefig(OUT/'figures'/(stem+'.svg'),bbox_inches='tight')
                fig.savefig(OUT/'figures'/(stem+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
    print('Capacity CDFs ready: 18 model/width populations, 108 curves; no experiments rerun',flush=True)
    return data,result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths',type=int,nargs=2,default=[256,512],choices=[64,128,256,512])
    generate(parser.parse_args().widths)
