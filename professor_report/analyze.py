"""Exact empirical analysis of saved estimator histograms; never loads a model."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import duckdb

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
SRC=ROOT/'Results/bdi_fpc'
REPS=['fp32','int16','int8']
WIDTHS=[32,64,128]
CODECS=['bdi','fpc']
KEY=['role','model','representation','block_size','codec']

def read(name):
    return pd.read_csv(SRC/(name+'.csv'),keep_default_na=False,low_memory=False)

def histogram_stats(d):
    h=d.groupby('returned_bytes').block_count.sum().sort_index()
    x=h.index.to_numpy(); n=h.to_numpy(dtype=np.int64); N=int(n.sum()); c=n.cumsum()
    B=int(d.block_size.iloc[0])
    r={'blocks':N,'estimated_bytes':int(x@n),'min':int(x[0]),'max':int(x[-1]),
       'mean':float(x@n/N),'raw_percent':100*float(n[x==B].sum()/N),
       'expanded_percent':100*float(n[x>B].sum()/N)}
    r['max_blocks']=int(n[-1]);r['max_percent']=100*float(n[-1]/N)
    for p in (50,90,95,99):
        r[f'p{p}']=int(x[np.searchsorted(c,int(np.ceil(N*p/100)))])
    for t in (.25,.5,.75,1):
        r[f'fit_{int(t*100)}']=100*float(n[x<=B*t].sum()/N)
    r['bin_1']=r['fit_25']; r['bin_2']=r['fit_50']-r['fit_25']
    r['bin_3']=r['fit_75']-r['fit_50']
    r['bin_4']=100-r['bin_1']-r['bin_2']-r['bin_3']-r['raw_percent']-r['expanded_percent']
    r['bin_5']=r['raw_percent']; r['bin_6']=r['expanded_percent']
    return r

def grouped_stats(d,keys):
    return pd.DataFrame([{**dict(zip(keys,k if isinstance(k,tuple) else (k,))),**histogram_stats(g)} for k,g in d.groupby(keys,sort=True)])

def save(d,name):
    d.to_csv(OUT/'tables'/f'{name}.csv',index=False,float_format='%.9g')

def load_histograms():
    w=read('block_size_histograms'); a=read('activation_block_size_histograms')
    w=w[(w.scope=='layer') & (w.layout=='layer-aligned') & w.codec.isin(CODECS)].copy()
    w['role']='weights'; w['layer']=w.layer_name
    a=a[(a.scope=='activation_module') & a.codec.isin(CODECS)].copy()
    a['role']='activation_'+a.tensor_role; a['layer']=a.module_name
    h=pd.concat([w,a],ignore_index=True)
    return h[['role','model','representation','block_size','codec','layer','returned_bytes','block_count']]

def load_metadata():
    w=read('layer_summary'); a=read('activation_module_summary')
    w=w[w.codec.isin(CODECS)].copy(); w['role']='weights'; w['layer']=w.layer_name; w['order']=w.layer_index
    a=a[a.codec.isin(CODECS)].copy(); a['role']='activation_'+a.tensor_role; a['layer']=a.module_name; a['order']=a.module_order
    return pd.concat([w,a],ignore_index=True)

def smoke_data():
    base=ROOT/'Results2/phase1_smoke_v2'
    manifest=json.loads((base/'experiment_manifest.json').read_text())
    assert manifest['status']=='complete' and not manifest.get('synthetic',False)
    con=duckdb.connect()
    path=(base/'raw').as_posix()
    q=f"""SELECT t.model,t.layer_name,t.layer_index,t.layer_type,t.data_role,t.representation,t.sample_id,
        s.block_id,s.logical_block_bytes,s.actual_source_bytes,s.is_tail,s.block_index,s.source_byte_offset,
        r.codec,r.selected_mode,r.canonical_codec_bytes,r.serialized_stream_bytes,r.payload_bits,
        r.metadata_bits,r.canonical_codec_bits,r.serialization_wrapper_bits,r.total_encoded_bits,r.round_trip_status
        FROM (SELECT * FROM read_parquet('{path}/block_results.parquet') UNION ALL
              SELECT * FROM read_parquet('{path}/activation_block_results.parquet')) r
        JOIN read_parquet('{path}/source_blocks.parquet') s USING(block_id)
        JOIN read_parquet('{path}/tensor_sources.parquet') t USING(source_id)
        WHERE t.representation IN ('fp32','int16','int8') AND s.logical_block_bytes IN (32,64,128)"""
    d=con.execute(q).df(); con.close()
    d['recorded_data_role']=d.data_role
    d['data_role']=d.data_role.replace({'weight':'weights'})
    assert set(d.data_role)=={'weights','activation_output'}
    assert d.round_trip_status.all()
    assert not d.duplicated(['block_id','codec']).any()
    assert (d.canonical_codec_bits==d.payload_bits+d.metadata_bits).all()
    assert (d.total_encoded_bits==d.canonical_codec_bits+d.serialization_wrapper_bits).all()
    assert (d.canonical_codec_bytes*8==d.canonical_codec_bits).all()
    save(d,'phase1_smoke_block_evidence')
    rows=[]
    for k,g in d.groupby(['data_role','representation','logical_block_bytes','codec','is_tail']):
        for basis in ('canonical_codec_bytes','serialized_stream_bytes'):
            hh=g.groupby(basis).size().rename('block_count').reset_index().rename(columns={basis:'returned_bytes'})
            hh['block_size']=k[2]
            summary=histogram_stats(hh)
            summary['equal_actual_source_percent']=100*float((g[basis]==g.actual_source_bytes).mean())
            summary['expanded_vs_actual_source_percent']=100*float((g[basis]>g.actual_source_bytes).mean())
            summary['actual_source_bytes_sum']=int(g.actual_source_bytes.sum())
            rows.append({**dict(zip(['role','representation','block_size','codec','is_tail'],k)),
                         'size_basis':basis,**summary})
    save(pd.DataFrame(rows),'phase1_smoke_summary')
    return d

def analyze():
    (OUT/'tables').mkdir(exist_ok=True)
    manifest=json.loads((SRC/'manifest.json').read_text())
    assert manifest['status']=='complete'
    h=load_histograms(); meta=load_metadata()
    checks=[]
    def checked(condition,message):
        if not condition: raise AssertionError(message)
        checks.append(message)
    checked((h.block_count>0).all(),'All histogram frequencies are positive integers')
    checked((h.returned_bytes<=h.block_size).all(),'Legacy estimators have no outputs above raw width: confirmed against histograms and C fallback')
    checked(not h.duplicated(KEY+['layer','returned_bytes']).any(),'No duplicated layer histogram keys')
    layer=grouped_stats(h,KEY+['layer'])
    layer=layer.merge(meta[KEY+['layer','module_type','layer_family','order','valid_bytes','padded_bytes','padding_bytes','compressed_bytes','element_count','representation_zero_fraction','quantization_induced_zero_fraction','fp32_zero_fraction']],on=KEY+['layer'],validate='one_to_one')
    checked((layer.blocks*layer.block_size==layer.padded_bytes).all(),'Every layer histogram block count agrees with padded bytes')
    checked((layer.estimated_bytes==layer.compressed_bytes).all(),'Every weighted histogram size agrees with layer compressed-byte totals')
    mh=h.groupby(KEY+['returned_bytes'],as_index=False).block_count.sum()
    models=grouped_stats(mh,KEY)
    totals=meta.groupby(KEY,as_index=False)[['valid_bytes','padded_bytes','padding_bytes','element_count']].sum()
    models=models.merge(totals,on=KEY,validate='one_to_one')
    zeros=meta[KEY+['element_count','representation_zero_fraction','quantization_induced_zero_fraction','fp32_zero_fraction']].copy()
    zcols=['representation_zero_fraction','quantization_induced_zero_fraction','fp32_zero_fraction']
    for z in zcols:zeros[z]*=zeros.element_count
    zeros=zeros.groupby(KEY,as_index=False)[['element_count']+zcols].sum()
    for z in zcols:zeros[z]/=zeros.element_count
    models=models.merge(zeros[KEY+zcols],on=KEY,validate='one_to_one')
    for file,scope in [('block_size_histograms','model'),('activation_block_size_histograms','activation_model')]:
        original=read(file); original=original[(original.scope==scope)&original.codec.isin(CODECS)]
        if file=='block_size_histograms':
            original=original[original.layout=='layer-aligned']; original['role']='weights'
        else: original['role']='activation_'+original.tensor_role
        check=mh.merge(original[KEY+['returned_bytes','block_count']],on=KEY+['returned_bytes'],suffixes=('_derived','_recorded'))
        checked(len(check)==len(original) and (check.block_count_derived==check.block_count_recorded).all(),f'{scope}: summed layers exactly reproduce saved model histograms')
    for file in ['model_summary','activation_model_summary']:
        d=read(file); d=d[d.codec.isin(CODECS)].copy()
        if file=='model_summary': d=d[d.layout=='layer-aligned'];d['role']='weights'
        else: d['role']='activation_'+d.tensor_role
        check=models.merge(d[KEY+['compressed_bytes','padded_bytes','valid_bytes']],on=KEY,suffixes=('_derived','_recorded'),validate='one_to_one')
        checked(len(check)==len(models[models.role.isin(d.role.unique())]) and (check.estimated_bytes==check.compressed_bytes).all() and (check.padded_bytes_derived==check.padded_bytes_recorded).all() and (check.valid_bytes_derived==check.valid_bytes_recorded).all(),f'{file}: bytes and sample volumes match independent summaries')
    overall=grouped_stats(h,['role','representation','block_size','codec'])
    balanced=[]; cdf=[]
    for k,g in mh.groupby(['role','representation','block_size','codec']):
        names=g.model.unique(); B=k[2]
        for capacity in range(B+1):
            pooled=100*g.loc[g.returned_bytes<=capacity,'block_count'].sum()/g.block_count.sum()
            probs=[100*x.loc[x.returned_bytes<=capacity,'block_count'].sum()/x.block_count.sum() for _,x in g.groupby('model')]
            cdf.append({**dict(zip(['role','representation','block_size','codec'],k)),'capacity_bytes':capacity,'block_weighted_percent':pooled,'model_balanced_percent':np.mean(probs),'models':len(names),'blocks':int(g.block_count.sum())})
        for p in (50,90,95,99):
            F=[x['model_balanced_percent'] for x in cdf[-(B+1):]]
            balanced.append({**dict(zip(['role','representation','block_size','codec'],k)), 'percentile':p,'capacity_bytes':int(np.searchsorted(F,p)), 'models':len(names)})
    diffs=[]
    for file in ['bdi_fpc_difference_histograms','activation_bdi_fpc_difference_histograms']:
        d=read(file)
        if file.startswith('activation'):
            d=d[d.scope=='activation_module'].copy();d['role']='activation_'+d.tensor_role;d['layer']=d.module_name
        else:
            d=d[(d.scope=='layer')&(d.layout=='layer-aligned')].copy();d['role']='weights';d['layer']=d.layer_name
        diffs.append(d[['role','model','representation','block_size','layer','bdi_minus_fpc_bytes','block_count']])
    diff=pd.concat(diffs,ignore_index=True)
    wins=[]
    for k,g in diff.groupby(['role','model','representation','block_size']):
        N=g.block_count.sum(); delta=g.bdi_minus_fpc_bytes
        row={**dict(zip(['role','model','representation','block_size'],k)),'blocks':int(N),'bdi_smaller_percent':100*g.loc[delta<0,'block_count'].sum()/N,'fpc_smaller_percent':100*g.loc[delta>0,'block_count'].sum()/N,'tie_percent':100*g.loc[delta==0,'block_count'].sum()/N,'bdi_minus_fpc_total_bytes':int(delta@g.block_count)}
        ref=models[(models.role==k[0])&(models.model==k[1])&(models.representation==k[2])&(models.block_size==k[3])].set_index('codec')
        checked(N==ref.loc['bdi','blocks']==ref.loc['fpc','blocks'] and row['bdi_minus_fpc_total_bytes']==ref.loc['bdi','estimated_bytes']-ref.loc['fpc','estimated_bytes'],f'Paired codec counts and byte margins agree: {k}')
        wins.append(row)
    patterns=[]
    for file in ['pattern_histograms','activation_pattern_histograms']:
        d=read(file);d=d[d.codec.isin(CODECS)]
        if file.startswith('activation'):
            d=d[d.scope=='activation_module'].copy();d['role']='activation_'+d.tensor_role
        else:
            d=d[(d.scope=='layer')&(d.layout=='layer-aligned')].copy();d['role']='weights'
        patterns.append(d[['role','model','representation','block_size','codec','category','count']])
    modes=pd.concat(patterns).groupby(KEY+['category'],as_index=False)['count'].sum()
    counts=modes.groupby(KEY,as_index=False)['count'].sum().merge(models,on=KEY)
    checked((counts['count']==np.where(counts.codec=='bdi',counts.blocks,counts.blocks*counts.block_size/4)).all(),'BDI modes count blocks; FPC pattern counters count all 32-bit source words, including fallback blocks')
    save(layer,'layer_distributions');save(models,'model_distributions');save(overall,'overall_distributions')
    save(mh,'exact_model_histograms');save(pd.DataFrame(cdf),'empirical_cdf');save(pd.DataFrame(balanced),'model_balanced_capacities')
    save(pd.DataFrame(wins),'paired_codec_comparison');save(modes,'codec_modes')
    # A deterministic single scan of the existing sample-summary CSV; no block-level data inferred.
    con=duckdb.connect();con.execute("SET memory_limit='1GB'");con.execute('SET threads=4')
    p=(SRC/'activation_summary.csv').as_posix()
    query=f"""SELECT model,sample_index,representation,codec,SUM(valid_bytes)::BIGINT valid_bytes,
       SUM(padded_bytes)::BIGINT padded_bytes,SUM(compressed_bytes)::BIGINT estimated_bytes,
       SUM(padded_bytes / block_size)::BIGINT blocks,COUNT(*) tensor_observations
       FROM read_csv('{p}',header=true,all_varchar=true) WHERE tensor_role='output'
       AND block_size='64' AND codec IN ('bdi','fpc')
       GROUP BY model,sample_index,representation,codec"""
    # Explicit casts avoid DuckDB's all-varchar arithmetic ambiguity.
    query=query.replace('SUM(valid_bytes)','SUM(CAST(valid_bytes AS BIGINT))').replace('SUM(padded_bytes)','SUM(CAST(padded_bytes AS BIGINT))').replace('SUM(compressed_bytes)','SUM(CAST(compressed_bytes AS BIGINT))').replace('SUM(padded_bytes / block_size)','SUM(CAST(padded_bytes AS BIGINT) / CAST(block_size AS BIGINT))')
    samples=con.execute(query).df();con.close()
    checked((samples.groupby(['model','representation','codec']).sample_index.nunique()==100).all(),'Each model/representation/codec includes exactly 100 activation inputs')
    for k,g in samples.groupby(['model','representation','codec']):
        ref=models[(models.role=='activation_output')&(models.model==k[0])&(models.representation==k[1])&(models.codec==k[2])&(models.block_size==64)].iloc[0]
        checked(g.estimated_bytes.sum()==ref.estimated_bytes and g.blocks.sum()==ref.blocks,f'100-sample totals reproduce output model histogram: {k}')
    samples['saving_percent']=100*(1-samples.estimated_bytes/samples.padded_bytes)
    save(samples,'activation_per_input_64B')
    smoke=smoke_data()
    paths=[SRC/(n+'.csv') for n in ['block_size_histograms','activation_block_size_histograms','layer_summary','activation_module_summary','model_summary','activation_model_summary','bdi_fpc_difference_histograms','activation_bdi_fpc_difference_histograms','pattern_histograms','activation_pattern_histograms','activation_summary']]+[SRC/'manifest.json']
    paths+=list((ROOT/'Results2/phase1_smoke_v2/raw').glob('*.parquet'))+[ROOT/'Results2/phase1_smoke_v2/experiment_manifest.json']
    hashes=[]
    for p in paths:
        sh=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''): sh.update(block)
        hashes.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sh.hexdigest()})
    save(pd.DataFrame(hashes),'source_hashes')
    (OUT/'validation.json').write_text(json.dumps({'status':'passed','checks':checks,'check_count':len(checks),'inference_or_compression_run':False,'quantile_rule':'smallest integer size with empirical CDF >= target','source_files':hashes},indent=2))
    print(overall[overall.block_size==64].to_string(index=False),flush=True)
    print('All',len(checks),'evidence checks passed',flush=True)
    return h,layer,models,overall,pd.DataFrame(cdf),pd.DataFrame(wins),modes,samples,smoke

if __name__=='__main__':analyze()
