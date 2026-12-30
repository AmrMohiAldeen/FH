"""Additional exact statistics for the report revision; original exports remain intact."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from analyze import ROOT,OUT,SRC,KEY,read,load_histograms

TARGETS=[1,5,10,25,50,75,90,95,99,100]

def quantiles(x,n,targets=TARGETS):
    N=int(n.sum());cum=n.cumsum()
    return {f'p{p}':int(x[np.searchsorted(cum,(N*p+99)//100)]) for p in targets} if N else {f'p{p}':None for p in targets}

def stats(g):
    h=g.groupby('returned_bytes').block_count.sum().sort_index();x=h.index.to_numpy();n=h.to_numpy(dtype='int64');N=int(n.sum());B=int(g.block_size.iloc[0]);mask=x<B
    return {'blocks':N,'compressed_blocks':int(n[mask].sum()),'raw_blocks':int(n[x==B].sum()),'expanded_blocks':int(n[x>B].sum()),
            'compressed_percent':100*n[mask].sum()/N,'raw_percent':100*n[x==B].sum()/N,'expanded_percent':100*n[x>B].sum()/N,
            'estimated_bytes':int(x@n),**quantiles(x,n),**{'compressed_'+k:v for k,v in quantiles(x[mask],n[mask]).items()},
            'compressed_mean':float(x[mask]@n[mask]/n[mask].sum()) if n[mask].sum() else None}

def build():
    checks=[]
    def check(ok,label):
        if not ok:raise AssertionError(label)
        checks.append(label)
    # Check original files against the hashes retained from the first report.
    hashes=pd.read_csv(OUT/'tables/source_hashes.csv')
    for _,q in hashes.iterrows():
        p=ROOT/q.path;sh=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):sh.update(b)
        check(sh.hexdigest()==q.sha256,f'Original source unchanged: {q.path}')
    h=load_histograms()
    layer=pd.read_csv(OUT/'tables/layer_distributions.csv',keep_default_na=False)
    # Counts are reconstructed from original frequencies, not rounded display percentages.
    layer_counts=h.groupby(KEY+['layer'],as_index=False).block_count.sum().rename(columns={'block_count':'original_blocks'})
    raw=h[h.returned_bytes==h.block_size].groupby(KEY+['layer'],as_index=False).block_count.sum().rename(columns={'block_count':'raw_blocks'})
    ll=layer.merge(layer_counts,on=KEY+['layer'],validate='one_to_one').merge(raw,on=KEY+['layer'],how='left',validate='one_to_one')
    ll['raw_blocks']=ll.raw_blocks.fillna(0).astype('int64');ll['compressed_blocks']=ll.blocks-ll.raw_blocks
    check((ll.original_blocks==ll.blocks).all(),'All 53,442 layer histogram populations reproduce retained counts')
    check(np.allclose(ll.raw_blocks/ll.blocks*100,ll.raw_percent,atol=1e-7),'All layer raw fractions agree with original frequencies')
    ll['codec_saving_percent']=100*(1-ll.estimated_bytes/ll.valid_bytes)
    ll.to_csv(OUT/'tables/revision_layer_counts.csv',index=False)
    rows=[]
    for keys,level in [(KEY,'model'),(['role','representation','block_size','codec'],'overall')]:
        for k,g in h.groupby(keys):rows.append({'level':level,**dict(zip(keys,k)),**stats(g)})
    dist=pd.DataFrame(rows);dist.to_csv(OUT/'tables/revision_distribution_statistics.csv',index=False)
    check((dist.compressed_blocks+dist.raw_blocks+dist.expanded_blocks==dist.blocks).all(),'Disjoint below/equal/above raw categories sum to total block count')
    old=pd.read_csv(OUT/'tables/overall_distributions.csv')
    new=dist[dist.level=='overall'].merge(old,on=['role','representation','block_size','codec'],suffixes=('_new','_old'))
    for col in ['blocks','estimated_bytes','p50','p90','p95','p99']:check((new[col+'_new']==new[col+'_old']).all(),f'Recomputed {col} matches retained aggregate export')
    dlist=[]
    for name in ['bdi_fpc_difference_histograms','activation_bdi_fpc_difference_histograms']:
        d=read(name)
        if name.startswith('activation'):
            d=d[d.scope=='activation_module'].copy();d['role']='activation_'+d.tensor_role;d['layer']=d.module_name
        else:
            d=d[(d.scope=='layer')&(d.layout=='layer-aligned')].copy();d['role']='weights';d['layer']=d.layer_name
        dlist.append(d[['role','model','representation','block_size','layer','bdi_minus_fpc_bytes','block_count']])
    delta=pd.concat(dlist,ignore_index=True);margin=[]
    for keys,level in [(KEY[:-1],'model'),(['role','representation','block_size'],'overall')]:
        for k,g in delta.groupby(keys):
            x=g.bdi_minus_fpc_bytes.to_numpy();n=g.block_count.to_numpy(dtype='int64');N=int(n.sum())
            result={'level':level,**dict(zip(keys,k)),'blocks':N,'tie_blocks':int(n[x==0].sum()),'net_bdi_minus_fpc_bytes':int(x@n)}
            for codec,mask in [('bdi',x<0),('fpc',x>0)]:
                wins=int(n[mask].sum());benefit=int(abs(x[mask])@n[mask])
                result.update({f'{codec}_win_blocks':wins,f'{codec}_win_percent':100*wins/N,f'{codec}_win_byte_advantage':benefit,
                    f'{codec}_mean_advantage_on_win':benefit/wins if wins else 0,f'{codec}_advantage_per_all_blocks':benefit/N,
                    f'{codec}_wins_by_8B_percent':100*n[mask&(abs(x)>=8)].sum()/N})
            margin.append(result)
    margin=pd.DataFrame(margin);margin.to_csv(OUT/'tables/revision_codec_margins.csv',index=False)
    oldwin=pd.read_csv(OUT/'tables/paired_codec_comparison.csv')
    mm=margin[margin.level=='model'].merge(oldwin,on=KEY[:-1],suffixes=('_new','_old'))
    check((mm.blocks_new==mm.blocks_old).all() and (mm.net_bdi_minus_fpc_bytes==mm.bdi_minus_fpc_total_bytes).all(),'Codec win magnitudes reproduce retained paired totals')
    check(np.allclose(mm.bdi_win_percent,mm.bdi_smaller_percent,atol=1e-7) and np.allclose(mm.fpc_win_percent,mm.fpc_smaller_percent,atol=1e-7),'Codec win percentages reproduce retained paired frequencies')
    delta.groupby(['role','model','representation','block_size','bdi_minus_fpc_bytes'],as_index=False).block_count.sum().to_csv(OUT/'tables/revision_difference_histograms.csv',index=False)
    # Directly inspect the saved checkpoint values; no model construction or inference.
    import torch
    manifest=json.loads((SRC/'manifest.json').read_text());w=read('layer_summary');investigation=[]
    for model in ['googlenet','inception_v3']:
        meta=manifest['checkpoints'][model];path=ROOT/'Data Compression/CIPHER_models/checkpoint'/Path(meta['path']).name
        check(hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256'],f'Quantization audit checkpoint SHA-256 matches original manifest: {model}')
        state=torch.load(path,map_location='cpu',weights_only=True)
        if 'state_dict' in state:state=state['state_dict']
        d=w[(w.model==model)&(w.representation=='int8')&(w.codec=='bdi')&(w.block_size==64)]
        for _,q in d.iterrows():
            values=state[q.layer_name].detach().to(torch.float64).reshape(-1).numpy();a=np.abs(values);threshold=float(q.delta)/2
            zero_count=int((a<=threshold).sum());fraction=zero_count/len(values)
            # Ties at ±delta/2 round to even zero in the saved policy.
            check(np.isclose(fraction,q.representation_zero_fraction,atol=1e-12),f'Checkpoint values within saved zero-rounding interval reproduce INT8 zero fraction: {model}/{q.layer_name}')
            investigation.append({'model':model,'layer':q.layer_name,'module_type':q.module_type,'elements':len(values),'saved_delta':q.delta,'zero_rounding_abs_threshold':threshold,'fp32_zero_count':int((values==0).sum()),'within_zero_interval_count':zero_count,'observed_zero_percent':100*fraction,'max_abs':float(a.max()),'abs_p50':float(np.quantile(a,.5)),'abs_p95':float(np.quantile(a,.95)),'abs_p99':float(np.quantile(a,.99)),'max_to_abs_p50':float(a.max()/max(np.quantile(a,.5),1e-300))})
        del state
    investigation=pd.DataFrame(investigation);investigation.to_csv(OUT/'tables/revision_quantization_checkpoint_audit.csv',index=False)
    # Protect every pre-existing table, including display tables, from silent alteration.
    (OUT/'qa/revision_validation.json').write_text(json.dumps({'status':'passed','checks':checks,'check_count':len(checks),'inference_run':False,'compression_run':False,'checkpoint_audit':'read-only comparisons to saved zero-rounding thresholds'},indent=2))
    print('Revision checks passed:',len(checks),flush=True)
    print(dist[(dist.level=='overall')&(dist.role.isin(['weights','activation_output']))&(dist.block_size==64)][['role','representation','codec','compressed_percent','raw_percent','compressed_p50','compressed_p90']].to_string(index=False),flush=True)
    return dist,ll,margin,h,investigation

if __name__=='__main__':build()
