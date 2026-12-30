"""Worst-case physical compression from verified saved blocks; no codec/inference calls.

Run from the workspace root with .analysis_deps on PYTHONPATH. Each configuration
is streamed once; small sufficient-statistic tables preserve exact distributions,
mode/feature associations and source locations. Configuration caches allow resume.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SWEEP = ROOT/'Results3/weight_widths_all_models_20261019'
VALID = ROOT/'Results3/validated_20261014'
DEST = OUT/'tables/tail_compression'
CACHE = OUT/'qa/tail_cache'
FIG = OUT/'figures'
VERSION = 1
FORMATS = {'packed':'_bytes', 'framed':'_framed_bytes', 'fallback':'_fallback_bytes'}
FEATURES = ['exact_zero_percentage','byte_entropy','unique_value_count',
            'repeated_32bit_fraction','fraction_delta_fits_int8']
IDENTITY = ['source_id','block_index','byte_offset','valid_bytes','is_tail','source_sha256']
NAMES = {'cct':'CCT','convnextv2_nano':'ConvNeXtV2 Nano','densenet121':'DenseNet121',
         'googlenet':'GoogLeNet','inception_v3':'Inception v3','mobilenet_v2':'MobileNetV2',
         'mobilenet_v4':'MobileNetV4','resnet18':'ResNet18','vgg16_bn':'VGG16-BN'}
GROUP = ['key','model','role','representation','policy','logical_bytes','codec','accounting','population']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

CODE_SHA_AT_IMPORT = sha(Path(__file__))

def js(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rel(path): return Path(path).resolve().relative_to(ROOT).as_posix()
def dump(path, data): Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')

def save(name, data):
    frame = data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    frame.to_csv(DEST/(name+'.csv'),index=False)
    frame.to_parquet(DEST/(name+'.parquet'),index=False,compression='zstd')
    return frame

def inventory():
    for path in [SWEEP/'status.json', SWEEP/'verification.json', VALID/'verification.json']:
        if js(path)['status'] not in ('complete','passed'): raise ValueError('Unverified '+str(path))
    configs = {}
    for item in js(SWEEP/'plan.json')['items']:
        marker = Path(item.get('reuse_manifest', SWEEP/'raw'/item['key']/'manifest.json'))
        if 'reuse_manifest_sha256' in item and sha(marker)!=item['reuse_manifest_sha256']:
            raise ValueError('Referenced manifest changed: '+str(marker))
        configs[item['key']] = (marker,'all_model_weight_sweep')
    # Completed validated scientific shards only. Exclude unfinished/smoke/legacy.
    for marker in sorted((VALID/'raw').glob('*/manifest.json')):
        m=js(marker)
        if m.get('status')=='complete' and m['key'] not in configs:
            configs[m['key']] = (marker,'validated_supplement')
    return configs

def files_for(marker,m):
    if m.get('storage')=='partitioned-parquet-v1':
        return [(marker.parent/'parts'/p['file'],p['sha256']) for p in m['partitions']]
    return [(marker.parent/'blocks.parquet',m['blocks_sha256'])]

def source_map(marker,m):
    path = (Path(m['source_manifest']).parent if 'source_manifest' in m else marker.parent)/'sources.parquet'
    cols=[c for c in pq.read_schema(path).names if c!='source_bytes']
    return path, {r['source_id']:r for r in pq.read_table(path,columns=cols).to_pylist()}

def components(data,codec,fmt):
    """Bit-exact accounting; framed mode occupies its existing 7-byte header."""
    payload=data[codec+'_payload_bits'].to_numpy()
    prefix=data[codec+'_prefix_bits'].to_numpy()
    selectors=data[codec+'_selector_bits'].to_numpy()
    align=data[codec+'_alignment_bits'].to_numpy()
    if fmt=='packed': return payload,prefix+selectors,align
    if fmt=='framed':
        # wrapper_bits is the saved difference between frame and canonical size.
        # Reassign its byte packing to the physical header/body for interpretation.
        mode_bits=4 if codec=='bdi' else 1
        metadata=56+prefix-mode_bits+selectors
        return payload,metadata,(-(payload+metadata))%8
    raw=data.valid_bytes.to_numpy()<=data[codec+'_bytes'].to_numpy()
    return (np.where(raw,data.valid_bytes.to_numpy()*8,payload),
            np.where(raw,8,8+prefix+selectors),np.where(raw,0,align))

def pick(frame, metric, n=10):
    order=np.lexsort((frame.block_index.to_numpy(),frame.source_id.to_numpy(),-frame[metric].to_numpy()))[:n]
    return frame.iloc[order]

def saved_batches(files,columns,hashes):
    """Coalesce tiny per-tensor partitions without loading stream byte columns."""
    pending=[];rows=0
    for path,expected in files:
        digest=sha(path)
        if digest!=expected:raise ValueError('Saved partition changed: '+str(path))
        hashes[rel(path)]=digest
        for batch in pq.ParquetFile(path).iter_batches(columns=columns,batch_size=131072):
            pending.append(pa.Table.from_batches([batch]));rows+=batch.num_rows
            if rows>=131072:
                yield pa.concat_tables(pending,promote_options='permissive').combine_chunks().to_batches(max_chunksize=131072)
                pending=[];rows=0
    if pending:yield pa.concat_tables(pending,promote_options='permissive').combine_chunks().to_batches(max_chunksize=131072)

def extract(key,marker,family,rehash=False):
    cache=CACHE/key; cache.mkdir(parents=True,exist_ok=True)
    m=js(marker); cfg=m.get('config',m)
    if m['status']!='complete': raise ValueError('Incomplete '+key)
    common={k:cfg[k] for k in ('model','representation','policy','logical_bytes')}
    common.update(key=key,role=m.get('role','weights'),family=family)
    files=files_for(marker,m); source_file,sources=source_map(marker,m)
    evidence=[marker,source_file]+([Path(m['source_manifest'])] if 'source_manifest' in m else [])+[p for p,h in files]
    signature=[dict(path=rel(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in evidence]
    done=cache/'done.json'
    if done.exists():
        old=js(done)
        if old['version']==VERSION and old['signature']==signature:
            if rehash:
                for p,h in files:
                    if sha(p)!=h: raise ValueError('Saved partition changed: '+str(p))
            if all(sha(cache/(n+'.parquet'))==h for n,h in old['outputs'].items()):
                print('Cached',key,flush=True)
                return {n:pd.read_parquet(cache/(n+'.parquet')) for n in old['outputs']},old
    expected_source=m.get('sources_sha256')
    if 'source_manifest' in m:expected_source=js(m['source_manifest'])['files']['sources.parquet']
    if expected_source and sha(source_file)!=expected_source:
        raise ValueError('Source directory changed: '+str(source_file))
    counts=defaultdict(Counter); joint=defaultdict(lambda:defaultdict(lambda:np.zeros(4+2*len(FEATURES))))
    locations=defaultdict(Counter); worst={}; hashes={rel(marker):sha(marker),rel(source_file):sha(source_file)}
    if 'source_manifest' in m:hashes[rel(m['source_manifest'])]=sha(m['source_manifest'])
    nrows=0; original_total=0
    columns=IDENTITY+FEATURES+['padding_bytes','round_trip_verified']
    for codec in ('bdi','fpc'):
        columns += [codec+s for s in list(FORMATS.values())+['_mode','_payload_bits','_prefix_bits','_selector_bits','_alignment_bits','_wrapper_bits']]
    for batches in saved_batches(files,columns,hashes):
        for batch in batches:
            data=batch.to_pandas(); nrows+=len(data); original_total+=int(data.valid_bytes.sum())
            if not ((data.valid_bytes>0)&(data.valid_bytes<=common['logical_bytes'])).all(): raise ValueError('Invalid source length')
            if not data.round_trip_verified.all(): raise ValueError('Unverified block')
            if not (data.padding_bytes==0).all(): raise ValueError('Unexpected source padding')
            if not np.array_equal(data.is_tail.to_numpy(), data.valid_bytes.to_numpy()!=common['logical_bytes']): raise ValueError('Tail mismatch')
            if not (data.byte_offset==data.block_index*common['logical_bytes']).all(): raise ValueError('Block identity mismatch')
            for codec in ('bdi','fpc'):
                packed=(data[codec+'_payload_bits']+data[codec+'_prefix_bits']+data[codec+'_selector_bits']+data[codec+'_alignment_bits'])
                if not (packed==8*data[codec+'_bytes']).all(): raise ValueError('Packed accounting')
                if not (packed+data[codec+'_wrapper_bits']==8*data[codec+'_framed_bytes']).all(): raise ValueError('Frame accounting')
                if not (data[codec+'_fallback_bytes']==1+np.minimum(data.valid_bytes,data[codec+'_bytes'])).all(): raise ValueError('Fallback accounting')
                for fmt,suffix in FORMATS.items():
                    size=data[codec+suffix].to_numpy(); pay,meta,pad=components(data,codec,fmt)
                    if not np.array_equal(pay+meta+pad,size*8): raise ValueError('Component accounting')
                    mode=data[codec+'_mode'].to_numpy()
                    if fmt=='fallback':mode=np.where(data.valid_bytes.to_numpy()<=data[codec+'_bytes'].to_numpy(),'fallback_raw','fallback_'+data[codec+'_mode'])
                    for is_tail,pop in [(False,'complete_blocks'),(True,'unpadded_tails')]:
                        mask=data.is_tail.to_numpy()==is_tail
                        if not mask.any(): continue
                        g=(codec,fmt,pop); sub=data.loc[mask]; x=size[mask]
                        v,c=np.unique(x,return_counts=True); counts[g].update({int(a):int(b) for a,b in zip(v,c)})
                        # Size/mode sufficient statistics retain conditional feature means.
                        tmp=pd.DataFrame(dict(size=x,mode=mode[mask],payload=pay[mask],metadata=meta[mask],alignment=pad[mask]))
                        for feature in FEATURES: tmp[feature]=pd.to_numeric(sub[feature],errors='coerce').to_numpy(dtype=float)
                        grouped=tmp.groupby(['size','mode'],sort=False)
                        sums=grouped.sum(numeric_only=True); nums=grouped.count()
                        values=np.column_stack([nums['payload'],sums['payload'],sums['metadata'],sums['alignment']]+
                                               [a for f in FEATURES for a in (sums[f],nums[f])])
                        for (s,mo),values_row in zip(sums.index,values):
                            a=joint[g][(int(s),str(mo))]
                            a+=values_row
                        # Exact source-size histograms preserve input identity and tensor location.
                        loc=pd.DataFrame(dict(source_id=sub.source_id.to_numpy(),size=x,original=sub.valid_bytes.to_numpy()))
                        locations[g].update({tuple(map(int,k)):int(v) for k,v in loc.groupby(['source_id','size','original'],sort=False).size().items()})
                        candidate=sub[IDENTITY+FEATURES].copy()
                        candidate['compressed_bytes']=x; candidate['codec_mode']=mode[mask]
                        candidate['payload_bits']=pay[mask];candidate['metadata_bits']=meta[mask];candidate['alignment_bits']=pad[mask]
                        candidate['expansion_factor']=x/sub.valid_bytes.to_numpy()
                        for metric in ('compressed_bytes','expansion_factor'):
                            wkey=(*g,metric)
                            reduced=pick(candidate,metric)
                            if wkey in worst:reduced=pick(pd.concat([worst[wkey],reduced],ignore_index=True),metric)
                            worst[wkey]=reduced
    if nrows!=m['blocks'] or original_total!=m['source_bytes']:raise ValueError('Manifest population mismatch')
    hist=[];modes=[];locs=[];examples=[]
    for g,h in counts.items():
        tag={**common,**dict(zip(('codec','accounting','population'),g))}
        for size,count in sorted(h.items()):hist.append({**tag,'compressed_bytes':size,'count':count})
        for (size,mode),a in joint[g].items():
            row={**tag,'compressed_bytes':size,'codec_mode':mode,'count':int(a[0]),'payload_bits':int(a[1]),'metadata_bits':int(a[2]),'alignment_bits':int(a[3])}
            for i,f in enumerate(FEATURES):row[f+'_sum']=a[4+2*i];row[f+'_n']=int(a[5+2*i])
            modes.append(row)
        for (sid,size,original),count in locations[g].items():
            src=sources[sid]
            locs.append({**tag,**{k:src[k] for k in ('layer','layer_type','tensor','sample_id')},'source_id':sid,
                         'compressed_bytes':size,'original_bytes':original,'count':count})
        for metric in ('compressed_bytes','expansion_factor'):
            for rank,r in enumerate(worst[(*g,metric)].to_dict('records'),1):
                src=sources[r['source_id']]
                examples.append({**tag,**{k:src[k] for k in ('layer','layer_type','tensor','sample_id','representation') if k in src and k!='representation'},
                    'tensor_representation':src.get('representation',common['representation']),
                    'ranking':metric,'rank':rank,**r,'original_bytes':r['valid_bytes'],
                    'compression_ratio':r['valid_bytes']/r['compressed_bytes'],'source_partition_manifest':rel(marker)})
    frames={n:pd.DataFrame(rows) for n,rows in [('histograms',hist),('size_modes',modes),('source_histograms',locs),('worst_blocks',examples)]}
    for n,f in frames.items():f.to_parquet(cache/(n+'.parquet'),index=False,compression='zstd')
    result=dict(version=VERSION,key=key,signature=signature,source_files=hashes,source_blocks=nrows,
                outputs={n:sha(cache/(n+'.parquet')) for n in frames})
    dump(done,result);print('Read',key,f'{nrows:,} blocks',flush=True)
    return frames,result

def qtile(sizes,counts,p):
    rank=(int(counts.sum())*int(round(p*1000))+999)//1000
    return int(sizes[np.searchsorted(np.cumsum(counts),max(1,rank))])

def summarize(hist,modes,locs,worst):
    summaries=[];capacities=[];cohorts=[];locations=[]
    # Grouped lookup avoids rescanning large location tables per configuration.
    mg={k:g for k,g in modes.groupby(GROUP,sort=False)}
    lg={k:g for k,g in locs.groupby(GROUP,sort=False)}
    for key,g in hist.groupby(GROUP,sort=False):
        tag=dict(zip(GROUP,key));g=g.sort_values('compressed_bytes');x=g.compressed_bytes.to_numpy(dtype=np.int64);n=g['count'].to_numpy(dtype=np.int64)
        total=int(n.sum());size_total=int(x@n);mm=mg[key];ll=lg[key]
        source_total=int((ll.original_bytes*ll['count']).sum())
        row={**tag,'n':total,'source_bytes':source_total,'encoded_bytes':size_total,'mean_bytes':size_total/total,
             **{name:qtile(x,n,p) for name,p in [('p50',.5),('p90',.9),('p95',.95),('p99',.99),('p999',.999),('max',1.)]}}
        row['max_ties']=int(n[-1]);row['max_frequency_percent']=100*n[-1]/total
        row['max_to_p50_factor']=row['max']/row['p50']
        row['p999_to_max_bytes']=row['max']-row['p999'];row['p50_to_max_bytes']=row['max']-row['p50']
        row['strict_above_p999_count']=int(n[x>row['p999']].sum())
        expanded=ll.compressed_bytes>ll.original_bytes
        row['expansion_count']=int(ll.loc[expanded,'count'].sum());row['expansion_percent']=100*row['expansion_count']/total
        row['compressing_count']=int(ll.loc[ll.compressed_bytes<ll.original_bytes,'count'].sum())
        row['equal_source_count']=total-row['compressing_count']-row['expansion_count']
        row['expansion_extra_bytes']=int(((ll.compressed_bytes-ll.original_bytes).clip(lower=0)*ll['count']).sum())
        row['max_expansion_factor']=float((ll.compressed_bytes/ll.original_bytes).max())
        for c in ('payload','metadata','alignment'):row[c+'_bits']=int(mm[c+'_bits'].sum())
        if sum(row[c+'_bits'] for c in ('payload','metadata','alignment'))!=size_total*8:raise ValueError('Aggregate components')
        row['metadata_plus_alignment_percent']=100*(row['metadata_bits']+row['alignment_bits'])/(size_total*8)
        row['p999_rank']=math.ceil(total*999/1000);row['p999_resolves_below_max']=row['p999_rank']<total
        summaries.append(row)
        for target,p in [(90,.9),(95,.95),(99,.99),(99.9,.999),(100,1.)]:
            cap=qtile(x,n,p);above=x>cap;over=int(n[above].sum())
            # Hypothetical overflow organizations; all directory costs excluded.
            capacities.append({**tag,'target_percent':target,'capacity_bytes_per_slot':cap,
                'actual_coverage_percent':100*(total-over)/total,'overflow_blocks':over,'n':total,
                'uniform_slot_array_bytes':cap*total,'overflow_full_stream_bytes':int(x[above]@n[above]),
                'overflow_excess_bytes':int((x[above]-cap)@n[above]),
                'slot_array_plus_full_overflow_bytes':cap*total+int(x[above]@n[above]),
                'slot_array_plus_split_overflow_bytes':cap*total+int((x[above]-cap)@n[above]),
                'exact_variable_stream_bytes':size_total,'directory_and_allocator_bytes_included':False})
        masks=[('all',np.ones(len(mm),bool)),('typical_le_p50',mm.compressed_bytes<=row['p50']),
               ('upper_ge_p99',mm.compressed_bytes>=row['p99']),('strict_above_p999',mm.compressed_bytes>row['p999']),('maximum',mm.compressed_bytes==row['max'])]
        # For tails with several valid lengths, mode/size joint statistics alone do
        # not identify expansion. Exact tail expansion remains in source/length tables.
        if tag['population']=='complete_blocks':masks.append(('expanded_complete',mm.compressed_bytes>tag['logical_bytes']))
        for label,mask in masks:
            sub=mm.loc[mask];nn=int(sub['count'].sum())
            if not nn:continue
            cols=['count','payload_bits','metadata_bits','alignment_bits']+[c for f in FEATURES for c in (f+'_sum',f+'_n')]
            for mode,ss in sub.groupby('codec_mode',sort=False)[cols].sum().iterrows():
                rr={**tag,'cohort':label,'codec_mode':mode,'count':int(ss['count']),'cohort_n':nn,'cohort_population_percent':100*nn/total}
                for f in FEATURES:
                    den=ss[f+'_n'];rr[f+'_mean']=ss[f+'_sum']/den if den else np.nan;rr[f+'_valid_n']=int(den)
                for c in ('payload','metadata','alignment'):rr[c+'_mean_bits']=ss[c+'_bits']/ss['count']
                cohorts.append(rr)
        ll=ll.copy();is_max=ll.compressed_bytes==row['max']
        ll['_max_count']=np.where(is_max,ll['count'],0)
        ll['_rare_count']=np.where(ll.compressed_bytes>row['p999'],ll['count'],0)
        ll['_exp_count']=np.where(ll.compressed_bytes>ll.original_bytes,ll['count'],0)
        ll['_max_input']=np.where(is_max,ll.sample_id,np.nan)
        ll['_encoded_total']=ll.compressed_bytes*ll['count']
        layer=ll.groupby(['layer','layer_type','tensor'],sort=False).agg(n=('count','sum'),
            max_blocks=('_max_count','sum'),strict_above_p999_blocks=('_rare_count','sum'),
            expansion_blocks=('_exp_count','sum'),observed_inputs=('sample_id','nunique'),
            max_inputs=('_max_input','nunique'),encoded_total=('_encoded_total','sum')).reset_index()
        layer['population_share_percent']=100*layer.n/total
        layer['max_rate_percent']=100*layer.max_blocks/layer.n
        layer['max_share_percent']=100*layer.max_blocks/row['max_ties']
        layer['mean_bytes']=layer.pop('encoded_total')/layer.n
        for column,value in tag.items():layer[column]=value
        locations.append(layer)
    summary=save('percentiles',summaries);save('capacity_targets',capacities);cause=save('tail_causes',cohorts)
    footprints=[]
    for key,g in summary.groupby(GROUP[:-1],sort=False):
        row=dict(zip(GROUP[:-1],key))
        for population,label in [('complete_blocks','complete'),('unpadded_tails','tail')]:
            sub=g[g.population==population]
            for column in ('n','source_bytes','encoded_bytes','payload_bits','metadata_bits','alignment_bits','expansion_count'):
                row[label+'_'+column]=int(sub[column].sum())
        for column,label in [('n','block'),('source_bytes','source'),('encoded_bytes','encoded')]:
            total=row['complete_'+column]+row['tail_'+column]
            row['total_'+column]=total
            row['tail_'+label+'_share_percent']=100*row['tail_'+column]/total
        footprints.append(row)
    save('population_footprints',footprints)
    contrasts=[]
    for key,g in cause.groupby(GROUP,sort=False):
        row=dict(zip(GROUP,key));body={}
        for label in ('typical_le_p50','maximum'):
            sub=g[g.cohort==label];nn=int(sub['count'].sum());values={'n':nn}
            values['raw_percent']=100*sub.loc[sub.codec_mode.isin(['raw','fallback_raw']),'count'].sum()/nn
            for f in FEATURES:
                den=sub[f+'_valid_n'].sum()
                values[f]=float((sub[f+'_mean']*sub[f+'_valid_n']).sum()/den) if den else np.nan
            for c in ('payload','metadata','alignment'):
                values[c+'_mean_bits']=float((sub[c+'_mean_bits']*sub['count']).sum()/nn)
            body[label]=values
            row.update({label+'_'+k:v for k,v in values.items()})
        row.update({'max_minus_typical_'+k:body['maximum'][k]-body['typical_le_p50'][k] for k in body['maximum'] if k!='n'})
        contrasts.append(row)
    save('tail_contrasts',contrasts)
    length_effects=[]
    for key,g in locs[locs.population=='unpadded_tails'].groupby(GROUP+['original_bytes'],sort=False):
        nn=int(g['count'].sum());encoded=int((g.compressed_bytes*g['count']).sum());valid=int(key[-1])
        length_effects.append({**dict(zip(GROUP+['original_bytes'],key)),'n':nn,
            'divisible_by_2':valid%2==0,'divisible_by_4':valid%4==0,'divisible_by_8':valid%8==0,
            'encoded_bytes':encoded,'mean_bytes':encoded/nn,'mean_extra_bytes':encoded/nn-valid,
            'max_bytes':int(g.compressed_bytes.max()),'max_expansion_factor':float(g.compressed_bytes.max()/valid),
            'expansion_count':int(g.loc[g.compressed_bytes>valid,'count'].sum())})
    save('tail_length_effects',length_effects)
    location=save('layer_tail_locations',pd.concat(locations,ignore_index=True))
    concentration=[]
    for key,group in location.groupby(GROUP,sort=False):
        s=group.sort_values(['max_blocks','tensor'],ascending=[False,True]);top=s.iloc[0]
        concentration.append({**dict(zip(GROUP,key)),'tensor_count':len(s),'tensors_with_max':int((s.max_blocks>0).sum()),
            'top_max_tensor':top.tensor,'top_max_layer':top.layer,'top_tensor_max_blocks':int(top.max_blocks),
            'top_tensor_max_share_percent':float(top.max_share_percent),
            'top_tensor_population_share_percent':float(top.population_share_percent),
            'top_tensor_max_lift':float(top.max_share_percent/top.population_share_percent),
            'top_five_max_share_percent':float(s.head(5).max_share_percent.sum())})
    save('location_concentration',concentration)
    # Exact percentile labels and maximum tie counts on the example rows.
    worst=worst.merge(summary[GROUP+['n','p50','p999','max','max_ties']],on=GROUP,validate='many_to_one')
    save('worst_blocks',worst)
    return summary,location

def reconcile(summary):
    checks=[]
    for family,path in [('all_model_weight_sweep',SWEEP/'tables/physical_sizes.csv'),('validated_supplement',VALID/'tables/physical_sizes.csv')]:
        published=pd.read_csv(path)
        keys=['model','representation','policy','logical_bytes','codec','accounting','population']
        if 'role' in published:keys.append('role')
        weight_keys={i['key'] for i in js(SWEEP/'plan.json')['items']}
        selected=summary[summary.key.isin(weight_keys)] if family=='all_model_weight_sweep' else summary[~summary.key.isin(weight_keys)]
        joined=selected.merge(published,on=keys,suffixes=('','_published'),validate='one_to_one')
        if len(joined)!=len(selected):raise ValueError('Missing published population')
        for c in ['n','source_bytes','encoded_bytes','p50','p90','p95','p99']:
            if not np.allclose(joined[c],joined[c+'_published'],rtol=0,atol=1e-8):raise ValueError('Published mismatch '+c)
        if not np.array_equal(joined['max'],joined.p100):raise ValueError('Published max mismatch')
        checks.append(dict(family=family,populations=len(joined),status='passed'))
    return checks

def plots(hist,summary,location):
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    records=[]
    def emit(fig,stem,title,analysis):
        # Explicit positions in physical inches avoid constrained-layout moving
        # an outside legend onto the title (or onto a panel's title).
        if fig.legends:
            for legend in fig.legends:
                legend.set_loc('upper center')
                legend.set_bbox_to_anchor((.5,1+.4/fig.get_figheight()),transform=fig.transFigure)
            fig.suptitle(title,fontsize=13,y=1+.8/fig.get_figheight())
        else:fig.suptitle(title,fontsize=13)
        fig.savefig(FIG/(stem+'.svg'),bbox_inches='tight');fig.savefig(FIG/(stem+'.png'),dpi=180,bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        records.append(dict(stem=stem,title=title,analysis=analysis))
    full=summary[(summary.role=='weights')&(summary.population=='complete_blocks')]
    with PdfPages(OUT/'tail_compression_figures.pdf') as pdf:
        for rep,policy in [('fp32','dynamic'),('int16','dynamic'),('int8','dynamic'),('int8','channel')]:
            for fmt in FORMATS:
                s=full[(full.representation==rep)&(full.policy==policy)&(full.accounting==fmt)]
                fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
                for ax,codec in zip(axes,['bdi','fpc']):
                    sub=s[s.codec==codec].copy();sub['label']=sub.model.map(NAMES)
                    mat=sub.pivot(index='label',columns='logical_bytes',values='max_frequency_percent').reindex([NAMES[k] for k in NAMES])
                    im=ax.imshow(mat,aspect='auto',vmin=0,vmax=100,cmap='Blues');ax.set_xticks(range(len(mat.columns)),mat.columns);ax.set_yticks(range(9),mat.index);ax.set(title=codec.upper(),xlabel='Logical block bytes')
                    for i in range(9):
                        for j in range(len(mat.columns)):ax.text(j,i,f'{mat.iloc[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if mat.iloc[i,j]>55 else '#172c3d')
                fig.colorbar(im,ax=axes,label='Blocks at MAX (%)',shrink=.8)
                emit(fig,f'T_max_frequency_{rep}_{policy}_{fmt}',f'How rare is the maximum? / {rep.upper()} {policy} / {fmt}',
                     'Each cell is the exact fraction of complete blocks tied at MAX. A high value makes the worst size an ordinary capacity state. Models remain separate; checkpoint quality limitations apply.')
        # At B=64 every representation and format receives a readable 9-model tail view.
        for rep,policy in [('fp32','dynamic'),('int16','dynamic'),('int8','dynamic'),('int8','channel')]:
            for fmt in FORMATS:
                s=hist[(hist.role=='weights')&(hist.population=='complete_blocks')&(hist.logical_bytes==64)&(hist.representation==rep)&(hist.policy==policy)&(hist.accounting==fmt)]
                fig,axes=plt.subplots(3,3,figsize=(10,7.1),layout='constrained')
                for ax,model in zip(axes.flat,NAMES):
                    for codec,color in [('bdi','#345f88'),('fpc','#b1844d')]:
                        q=s[(s.model==model)&(s.codec==codec)].sort_values('compressed_bytes'); y=q['count'].cumsum()/q['count'].sum()*100
                        ax.step(np.r_[0,q.compressed_bytes],np.r_[0,y],where='post',color=color,label=codec.upper())
                    ax.set(title=NAMES[model],ylim=(89.8,100.1),xlim=(0,73),xlabel='Physical bytes',ylabel='Coverage (%)');ax.axvline(64,color='gray',lw=.7);ax.grid(alpha=.2)
                fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
                emit(fig,f'T_tail_cdf_{rep}_{policy}_{fmt}',f'Tail coverage at 64 B / {rep.upper()} {policy} / {fmt}',
                     'Exact step CDFs zoom to 90–100% coverage. The last jump and its horizontal position show whether high-percentile provisioning saves capacity. Complete blocks only; each panel uses its own block denominator.')
        for fmt in FORMATS:
            s=hist[(hist.role=='weights')&(hist.population=='complete_blocks')&(hist.logical_bytes==64)&(hist.representation=='int8')&(hist.policy=='dynamic')&(hist.accounting==fmt)]
            fig,axes=plt.subplots(3,3,figsize=(10,7.1),layout='constrained')
            for ax,model in zip(axes.flat,NAMES):
                for codec,color in [('bdi','#345f88'),('fpc','#b1844d')]:
                    q=s[(s.model==model)&(s.codec==codec)]
                    offset=-.18 if codec=='bdi' else .18
                    ax.bar(q.compressed_bytes+offset,100*q['count']/q['count'].sum(),width=.36,color=color,label=codec.upper())
                ax.set(title=NAMES[model],yscale='log',xlabel='Physical bytes',ylabel='Blocks (%)');ax.axvline(64,color='gray',lw=.7);ax.grid(alpha=.2)
            fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
            emit(fig,f'T_histogram_int8_dynamic_{fmt}',f'Body and rare size states / INT8 tensor / {fmt}',
                 'Logarithmic frequency exposes small size-state populations beside large raw-mode spikes. Empty sizes carry zero observations and are omitted. The exact per-configuration histograms are exported for every width and representation.')
        for rep in ('fp32','int16','int8'):
            for fmt in FORMATS:
                all_scopes=hist[(hist.role=='activations')&(hist.representation==rep)&(hist.accounting==fmt)]
                s=all_scopes[all_scopes.population=='complete_blocks']
                keys=list(all_scopes.key.unique());fig,axes=plt.subplots(3,2,figsize=(10,7.1),layout='constrained')
                for ax,key in zip(axes.flat,keys):
                    if key not in set(s.key):ax.text(.5,.5,'No complete blocks\nSee separate unpadded-tail tables',ha='center',va='center',transform=ax.transAxes,fontsize=9)
                    for codec,color in [('bdi','#345f88'),('fpc','#b1844d')]:
                        q=s[(s.key==key)&(s.codec==codec)].sort_values('compressed_bytes');y=q['count'].cumsum()/q['count'].sum()*100
                        ax.step(np.r_[0,q.compressed_bytes],np.r_[0,y],where='post',color=color,label=codec.upper())
                    model=all_scopes.loc[all_scopes.key==key,'model'].iloc[0];title=NAMES[model]+(' / late-BN scope' if 'latebn' in key else ' / default scope')
                    ax.set(title=title,ylim=(89.8,100.1),xlim=(0,73),xlabel='Physical bytes',ylabel='Coverage (%)');ax.grid(alpha=.2);ax.axvline(64,color='gray',lw=.7)
                for ax in list(axes.flat)[len(keys):]:ax.set_visible(False)
                fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
                emit(fig,f'T_activation_tail_cdf_{rep}_{fmt}',f'Scoped activation tails / {rep.upper()} / {fmt}',
                     'FP32-forward captures represented post hoc using fixed training calibration, complete 64 B blocks. Selection scopes remain separate; Inception default and late-BN scopes overlap and must not be pooled. Curves cover only the recorded locations and 100 inputs.')
        selected=location[(location.role=='weights')&(location.population=='complete_blocks')&(location.logical_bytes==64)&
                          (location.representation=='int8')&(location.policy=='dynamic')&(location.accounting=='packed')]
        fig,axes=plt.subplots(3,3,figsize=(10,7.1),layout='constrained')
        for ax,model in zip(axes.flat,NAMES):
            for codec,color in [('bdi','#345f88'),('fpc','#b1844d')]:
                s=selected[(selected.model==model)&(selected.codec==codec)]
                ax.scatter(s.population_share_percent,s.max_share_percent,s=12,alpha=.65,color=color,label=codec.upper())
            lim=max(5,float(selected.loc[selected.model==model,['population_share_percent','max_share_percent']].max().max())*1.1)
            ax.plot([0,lim],[0,lim],color='gray',lw=.7,ls='--');ax.set(title=NAMES[model],xlim=(0,lim),ylim=(0,lim),xlabel='Tensor share of all blocks (%)',ylabel='Tensor share of maxima (%)');ax.grid(alpha=.2)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=2)
        emit(fig,'T_location_concentration','Tensor volume versus concentration of maxima',
             'Complete 64 B INT8 tensor-policy packed weight blocks. Each point is a tensor. Above the diagonal means a disproportionate share of maximum-size blocks; near the diagonal means contribution tracks tensor volume. Source order is logical, not a physical address trace.')
        fig,axes=plt.subplots(1,3,figsize=(10,4.5),layout='constrained')
        for ax,fmt in zip(axes,FORMATS):
            ss=full[full.accounting==fmt];d=ss.groupby('logical_bytes')[['p50','p999','max']].mean()
            for c,color in [('p50','#345f88'),('p999','#b1844d'),('max','#912f40')]:ax.plot(d.index,d[c]/d.index,marker='o',label=c.upper())
            ax.set(title=fmt,xlabel='Logical block bytes',ylabel='Physical / logical bytes');ax.grid(alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
        emit(fig,'T_typical_vs_max','Typical and worst capacity across block widths',
             'Each point equally weights the 72 model × representation/policy × codec configurations at that width. These means compare percentile levels, not a pooled percentile. Format curves retain their own physical costs.')
        tails=summary[(summary.role=='weights')&(summary.population=='unpadded_tails')]
        fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
        for ax,pop in zip(axes,['complete_blocks','unpadded_tails']):
            ss=summary[(summary.role=='weights')&(summary.population==pop)]
            for fmt,color in zip(FORMATS,['#345f88','#b1844d','#912f40']):
                d=ss[ss.accounting==fmt].groupby('logical_bytes').max_expansion_factor.max();ax.plot(d.index,d.values,marker='o',color=color,label=fmt)
            ax.set(title=pop.replace('_',' '),xlabel='Logical block bytes',ylabel='Largest encoded / valid bytes');ax.grid(alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
        emit(fig,'T_tail_expansion','Partial tails amplify fixed overhead',
             'For each width and format, show the largest expansion factor across weight configurations. Tail ratios use actual valid bytes. A short tensor tail can expand strongly in relative terms while costing few absolute bytes.')
    dump(OUT/'qa/tail_figure_index.json',records)
    return records

def main(rehash=False):
    for p in [DEST,CACHE,FIG]:p.mkdir(parents=True,exist_ok=True)
    frames=defaultdict(list);sources={};blocks=0;scope=[]
    for key,(marker,family) in inventory().items():
        f,m=extract(key,marker,family,rehash)
        for name,data in f.items():frames[name].append(data)
        sources.update(m['source_files']);blocks+=m['source_blocks']
        first=f['histograms'].iloc[0]
        scope.append({**{k:first[k] for k in GROUP[:6]},'family':family,'manifest':rel(marker),'blocks':m['source_blocks']})
    data={n:pd.concat(v,ignore_index=True) for n,v in frames.items()}
    hist=data['histograms'].sort_values(GROUP+['compressed_bytes']).reset_index(drop=True)
    hist['cumulative_count']=hist.groupby(GROUP,sort=False)['count'].cumsum()
    hist['population_n']=hist.groupby(GROUP,sort=False)['count'].transform('sum')
    hist['cdf_percent']=100*hist.cumulative_count/hist.population_n
    hist=save('histograms',hist);save('size_modes',data['size_modes']);save('source_histograms',data['source_histograms']);save('scope',scope)
    summary,location=summarize(hist,data['size_modes'],data['source_histograms'],data['worst_blocks'])
    coverage=[]
    for item in scope:
        selected=summary[summary.key==item['key']]
        for codec in ('bdi','fpc'):
            for fmt in FORMATS:
                for population in ('complete_blocks','unpadded_tails'):
                    s=selected[(selected.codec==codec)&(selected.accounting==fmt)&(selected.population==population)]
                    row={**{k:item[k] for k in GROUP[:6]},'codec':codec,'accounting':fmt,'population':population,
                         'n':0,'available':False,**{c:np.nan for c in ['p50','p90','p95','p99','p999','max']}}
                    if len(s):row.update(s.iloc[0][['n','p50','p90','p95','p99','p999','max']].to_dict());row['available']=True
                    coverage.append(row)
    save('population_coverage',coverage)
    checks=reconcile(summary)
    figures=plots(hist,summary,location)
    for p in [SWEEP/'plan.json',SWEEP/'status.json',SWEEP/'verification.json',VALID/'verification.json',SWEEP/'tables/physical_sizes.csv',VALID/'tables/physical_sizes.csv']:sources[rel(p)]=sha(p)
    sources[rel(Path(__file__))]=CODE_SHA_AT_IMPORT
    result=dict(status='passed',version=VERSION,configurations=len(scope),source_blocks=blocks,populations=len(summary),
        new_codec_calls=0,new_forward_calls=0,quantile='nearest rank ceil(n*p); integer bytes; P99.9=999/1000',
        population_contract='complete_blocks and unpadded_tails, never pooled; model/role/representation/policy/width/codec/format separate',
        verification='Every source partition SHA-256 checked on extraction; stat-preserving cache reuse; --rehash rechecks partition bytes. All rows checked for recorded verification, exact accounting and identities. Summary reconciles to previously verified publications.',
        checks=checks,source_files=sources,figures=len(figures),outputs={rel(p):sha(p) for p in sorted(DEST.glob('*')) if p.suffix in ('.csv','.parquet')})
    dump(OUT/'qa/tail_analysis_validation.json',result)
    write_findings(summary,location)
    print(f'Tail analysis ready: {len(scope)} configurations, {blocks:,} block observations, {len(summary)} separate populations',flush=True)
    return summary,figures

def write_findings(summary,location):
    full=summary[summary.population=='complete_blocks'];tails=summary[summary.population=='unpadded_tails']
    rare=full[full.p999_to_max_bytes>0].sort_values('p999_to_max_bytes',ascending=False)
    text=f'''# Worst-case and tail compression

The analysis reuses {summary.key.nunique()} completed scientific configurations. Each
model, role, experiment representation/policy, logical block width, codec and physical
format is separate. Earlier referenced weight runs occur once. Historical capped
estimators, different-version bounded smoke runs, synthetic previews and unfinished
shards are excluded. Scoped activation captures are included with their original
selection and calibration policy; they do not imply all-model activation coverage.

## Definitions and reproducibility

Percentiles use exact nearest rank ceil(n*p), including P99.9 = ceil(999*n/1000).
P50/P90/P95/P99/P99.9/MAX are integer physical bytes. Complete source blocks and
unpadded tails have separate denominators. Tail size percentiles mix different valid
lengths; expansion factors always divide by actual valid source length. Compression
ratio is original/encoded; expansion factor is encoded/original. MAX includes its
exact tie count and frequency. Worst tables show the first ten blocks by absolute
size and first ten by expansion factor per population, with deterministic source/index
tie breaking. They are examples, not an exhaustive listing of every maximum tie.
Source histograms retain every maximum location and input frequency without exporting
millions of identical ties. Block indices and offsets reset at each source tensor/input.

Physical accounting is bit exact. Packed metadata comprises mode/prefix and BDI
selector bits. Payload includes BDI explicit base and deltas. Framed metadata includes
the existing 56-bit frame header; its mode replaces the canonical mode. Body alignment
is recomputed from recorded bit counts. Fallback RAW has valid_bytes*8 payload and an
8-bit flag; fallback compressed has canonical payload/metadata/alignment plus that flag.
No source zero padding is charged; tails are unpadded. External directories, shape,
allocator alignment, saved quantization scales, overflow pointers and hardware ECC
are outside these per-block streams. No invented cache-line alignment is added.

Capacity targets are the minimum integer slot bytes covering at least the requested
block fraction. Discrete ties often yield more coverage. uniform_slot_array_bytes is
n*capacity; it does not store overflowing data by itself. Two explicit hypothetical
totals add either entire overflow streams or just excess bytes beyond the slot. Both
exclude allocator and directory costs; exact_variable_stream_bytes is the observed
stream sum. These are storage models, not achieved hardware allocation measurements.

Run `python experiments_report_v2/tail_analysis.py --rehash` with `.analysis_deps` on
PYTHONPATH. No codec or model is invoked. Checkpoints, producing verifiers, partitions,
derived table hashes and reconciliation counts are in `qa/tail_analysis_validation.json`.
Per-configuration caches resume extraction; --rehash checks source bytes on reuse.

## Observed tails

Of {len(full):,} complete-block codec/format populations, {int((full.p999_to_max_bytes==0).sum()):,}
have P99.9 = MAX and {len(rare):,} have a positive final gap. Maximum tie frequency
ranges from {full.max_frequency_percent.min():.6g}% to {full.max_frequency_percent.max():.6g}%.
There are {len(tails):,} separate nonempty partial-tail populations. A zero P99.9-to-MAX
gap does not imply that typical blocks equal MAX: compare P50, maximum frequency,
and the whole histogram. For fewer than 1,000 observations, nearest-rank P99.9 must
equal MAX; `p999_resolves_below_max` explicitly identifies this resolution limit.

'''
    text+='Largest positive complete-block gaps (configuration/codec/format, P50, P99.9, MAX, maximum frequency):\n\n'
    if rare.empty:text+='None observed. The maximum is a common size state in every complete-block population.\n'
    for r in rare.head(12).itertuples():text+=f'- {r.key} / {r.codec} / {r.accounting}: {r.p50}, {r.p999}, {r.max} B; MAX {r.max_frequency_percent:.6g}% of {r.n:,} blocks.\n'
    resolved=full[full.p999_resolves_below_max]
    text+=f'\n{len(resolved):,} complete-block populations have P99.9 rank below the final observation; {int((resolved.p999_to_max_bytes==0).sum()):,} of them still have P99.9 = MAX. P90 is below MAX in {int((full.p90<full["max"]).sum())}, P95 in {int((full.p95<full["max"]).sum())}, and P99 in {int((full.p99<full["max"]).sum())} populations. Formats of one source configuration are separate accounting observations, not independent replications.\n'
    selected=full[(full.role=='weights')&(full.logical_bytes==64)&(full.representation=='int8')&(full.policy=='dynamic')&(full.accounting=='packed')]
    text+='\nComplete INT8 tensor-policy 64-byte packed populations:\n\n|Model|Codec|P50|P99.9|MAX|MAX %|Expansion %|\n|---|---|---:|---:|---:|---:|---:|\n'
    for r in selected.itertuples():text+=f'|{r.model}|{r.codec}|{r.p50}|{r.p999}|{r.max}|{r.max_frequency_percent:.4f}|{r.expansion_percent:.4f}|\n'
    expanded=pd.read_parquet(DEST/'tail_causes.parquet')
    expanded=expanded[(expanded.cohort=='expanded_complete')&(expanded.role=='weights')&(expanded.logical_bytes==64)&
                      (expanded.representation=='int8')&(expanded.policy=='dynamic')&(expanded.codec=='fpc')&(expanded.accounting=='framed')]
    text+='\nFramed FPC compressed-mode expansion at this width (canonical saving smaller than frame cost):\n\n'
    for model,g in expanded.groupby('model',sort=False):
        count=int(g.loc[g.codec_mode=='fpc','count'].sum())
        text+=f'- {model}: {count:,} complete blocks use compressed FPC mode but exceed 64 B when framed.\n'
    footprint=pd.read_parquet(DEST/'population_footprints.parquet')
    footprint=footprint[(footprint.role=='weights')&(footprint.logical_bytes==64)&(footprint.representation=='int8')&(footprint.policy=='dynamic')&(footprint.codec=='bdi')&(footprint.accounting=='packed')]
    text+='\nTail volume in 64 B INT8 tensor-policy BDI packed streams:\n\n'
    for r in footprint.itertuples():text+=f'- {r.model}: {r.tail_n:,} tails, {r.tail_encoded_bytes:,} tail stream bytes, {r.tail_encoded_share_percent:.5f}% of complete-plus-tail stream bytes.\n'
    conc=pd.read_parquet(DEST/'location_concentration.parquet')
    cc=conc[(conc.role=='weights')&(conc.logical_bytes==64)&(conc.representation=='int8')&(conc.policy=='dynamic')&(conc.accounting=='packed')]
    text+='\nWhere maxima occur in those same populations (share is compared with tensor volume):\n\n'
    for r in cc.itertuples():text+=f'- {r.model}/{r.codec}: {r.top_max_tensor} supplies {r.top_tensor_max_share_percent:.3f}% of maxima from {r.top_tensor_population_share_percent:.3f}% of blocks ({r.top_tensor_max_lift:.3f}x relative concentration); top five tensors supply {r.top_five_max_share_percent:.3f}%.\n'
    cause=pd.read_parquet(DEST/'tail_causes.parquet')
    cause=cause[(cause.role=='weights')&(cause.logical_bytes==64)&(cause.representation=='int8')&(cause.policy=='dynamic')&(cause.accounting=='packed')&cause.cohort.isin(['typical_le_p50','maximum'])]
    text+='\nConditional structural observations for those populations:\n\n'
    for (key,codec),g in cause.groupby(['key','codec'],sort=False):
        parts=[]
        for cohort,ss in g.groupby('cohort',sort=False):
            nn=ss['count'].sum();raw=ss.loc[ss.codec_mode=='raw','count'].sum()/nn*100
            zero=float((ss.exact_zero_percentage_mean*ss['count']).sum()/nn)
            entropy=float((ss.byte_entropy_mean*ss['count']).sum()/nn)
            parts.append(f'{cohort}: RAW {raw:.3f}%, mean zeros {zero:.3f}%, byte entropy {entropy:.3f} bits')
        text+=f'- {key}/{codec}: '+ '; '.join(parts)+'.\n'
    text+='''
## What causes the difficult blocks?

`tail_causes` contrasts the P50-and-below body, P99-and-above upper body, strict
above-P99.9 exceptions, and all maximum ties. Inclusive upper cohorts may be large
when a percentile lies on a raw spike; the strict exceptional cohort avoids calling
that whole spike a rare tail. Codec mode and payload/metadata/alignment explain the
emitted size directly. Zero fraction, byte entropy, repeated words, unique values and
small-delta fraction provide descriptive associations, not causal intervention tests.
An entropy average alone cannot prove a codec's pattern failure; the recorded mode
is the direct evidence of the format selected.

RAW selection caps the packed candidate at valid+1 bytes in both codecs. Thus extreme
absolute expansion is bounded by the implementation's raw candidate, while a frame
can spend seven bytes above valid RAW length. Fallback still needs its one-byte flag;
it can lose one byte relative to packed for a compressed stream, and RAW on ties can
discard a codec mode without changing the observed size. Full-block physical expansion
can therefore be common header cost, rather than a few runaway encodings. The saved
bit accounting, rather than a capped legacy estimator, makes that distinction visible.

Tail length can also restrict mode eligibility: FPC only attempts its compressed
32-bit-word patterns when valid length is divisible by four. Non-word-aligned tails
therefore take RAW even when their byte distribution looks simple. BDI base/delta
candidates have their own base-width divisibility constraints. `tail_length_effects`
retains each exact valid tail length, its divisibility, expansion and size cost so
these format constraints can be distinguished from high-entropy source values.

## Frequency, location and architectural opportunities

`layer_tail_locations` reports each layer/tensor's population share, MAX rate and share
of all MAX blocks, strict exception count, expansion count and observed-input coverage.
The full source-size histogram preserves sample IDs for scoped activations. Concentration
must be judged against layer volume: a large layer may contribute many maxima without
a higher maximum rate. No physical address, access order, lifetime or concurrent-live
population was recorded here. Logical tensor locality supports investigating placement
policies; it does not establish spatial locality in a deployed memory system.

When P99.9 equals MAX, a P99.9 slot buys no capacity reduction over a MAX slot. Inspect
P90/P95 targets and their measured overflow volume before proposing a small overflow
pool. When a positive final gap is genuinely rare and tied to a few tensors, a tensor
exception directory or separate capacity class is a candidate. Compare the modeled
full-stream and split-stream totals, then add real pointers, alignment and traffic.
Payload-dominated RAW regions suggest bypass/RAW placement; metadata-dominated short
tails suggest a shared tail area or coalesced framing, requiring a new format evaluation.
Static weights can use measured tensor classes; activations need disjoint-input validation
and an overflow guarantee. None of these designs has been implemented or benchmarked.

Five supplied checkpoints have near-chance classifier baselines; their distributions
describe those saved files. Conclusions about trained models need useful trained
checkpoint identities. Representation changes and preserved 1D FP32 tensors under the
channel policy must also be retained when interpreting cross-model comparisons.
'''
    (OUT/'tail_compression_findings.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--rehash',action='store_true')
    main(parser.parse_args().rehash)
