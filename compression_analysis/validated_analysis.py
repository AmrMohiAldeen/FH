"""Exact summaries of completed validated shards; never pool unfinished runs."""
import collections,json,math
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
from .validated_experiments import OUT
from .phase1_io import write_json

def quantile(values,p):
    values=np.sort(np.asarray(values))
    if not len(values):return np.nan
    return float(values[max(0,math.ceil(len(values)*p/100)-1)])

def runs(values):
    values=np.asarray(values,dtype=bool)
    if not len(values):return []
    breaks=np.r_[0,np.flatnonzero(values[1:]!=values[:-1])+1,len(values)]
    return [(bool(values[a]),int(b-a),int(a)) for a,b in zip(breaks[:-1],breaks[1:])]

def score(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,float);pred=p>=.5
    recalls=[float((pred[y==v]==v).mean()) for v in (False,True) if np.any(y==v)]
    return dict(n=len(y),accuracy_percent=100*float((pred==y).mean()),balanced_accuracy_percent=100*np.mean(recalls),
                brier=float(np.mean((p-y)**2)),fit_percent=100*float(y.mean()))

def summarize(frame,column):
    x=frame[column].to_numpy();valid=frame.valid_bytes.to_numpy();b=frame.logical_bytes.iloc[0]
    return dict(n=len(x),source_bytes=int(valid.sum()),encoded_bytes=int(x.sum()),mean=float(x.mean()),
                saved_percent=100*(1-float(x.sum())/valid.sum()),compress_percent=100*float(np.mean(x<valid)),
                raw_percent=100*float(np.mean(x==valid)),expansion_percent=100*float(np.mean(x>valid)),
                **{f'p{p}':quantile(x,p) for p in (1,5,10,25,50,90,95,99,100)},
                **{f'fit_{c}':100*float(np.mean(x<=c)) for c in sorted(set([b//4,b//2,3*b//4,32,64]))},
                fit_quarter=100*float(np.mean(x<=b/4)),fit_half=100*float(np.mean(x<=b/2)),fit_threequarter=100*float(np.mean(x<=3*b/4)))

def main():
    tables=OUT/'tables';tables.mkdir(exist_ok=True)
    physical=[];layers=[];worst=[];spatial=[];run_rows=[];groups=[];redundancy=[];near=[];stability=[];predict=[];structures=[];matched=[];scope=[];histograms=[];modes=[]
    for file in sorted((OUT/'raw').glob('*/manifest.json')):
        manifest=json.loads(file.read_text())
        if manifest.get('status')!='complete':continue
        folder=file.parent
        columns=[n for n in pq.read_schema(folder/'blocks.parquet').names if not n.endswith('_stream')]
        df=pq.read_table(folder/'blocks.parquet',columns=columns).to_pandas();sources=pq.read_table(folder/'sources.parquet').to_pylist()
        common={k:manifest[k] for k in ('key','model','role','representation','policy','logical_bytes')};scope.append({**common,'blocks':len(df),'sources':len(sources),'source_bytes':manifest['source_bytes'],'scale_directory_bytes':manifest['scale_directory_bytes']})
        full=df[~df.is_tail].copy();width=manifest['logical_bytes']
        for codec in ('bdi','fpc'):
            for population,data in [('complete_blocks',full),('unpadded_tails',df[df.is_tail]),('all_including_unpadded_tails',df)]:
                if data.empty:continue
                for accounting,col in [('packed',codec+'_bytes'),('framed',codec+'_framed_bytes'),('fallback',codec+'_fallback_bytes')]:
                    stats=summarize(data,col);physical.append({**common,'codec':codec,'accounting':accounting,'population':population,**stats,
                        'encoded_plus_scale_directory_bytes':stats['encoded_bytes']+manifest['scale_directory_bytes'] if population=='all_including_unpadded_tails' else None})
                    for size,count in data[col].value_counts().sort_index().items():
                        histograms.append({**common,'codec':codec,'accounting':accounting,'population':population,'encoded_bytes':int(size),'count':int(count)})
                    maxsize=data[col].max();w=data[data[col]==maxsize].sort_values(['source_id','block_index']).iloc[0]
                    worst.append({**common,'codec':codec,'accounting':accounting,'population':population,'max_bytes':int(maxsize),
                        'n_tied_worst':int((data[col]==maxsize).sum()),**{k:w[k] for k in ('layer','layer_type','tensor','sample_id','source_id','block_index','byte_offset','valid_bytes','source_sha256')}})
            col=codec+'_bytes'
            for mode,g in full.groupby(codec+'_mode'):
                modes.append({**common,'codec':codec,'mode':mode,'n':len(g),'encoded_bytes':int(g[col].sum()),
                  **({f'pattern_{b:03b}_count':int(g[f'pattern_{b:03b}_count'].sum()) for b in range(8)} if codec=='fpc' else {})})
            for (index,layer,kind),g in full.groupby(['layer_index','layer','layer_type'],sort=False):
                layers.append({**common,'codec':codec,'layer_index':index,'layer':layer,'layer_type':kind,**summarize(g,col),
                    'zero_percent':float(g.exact_zero_percentage.mean()),'entropy_mean':float(g.byte_entropy.mean()),
                    'unique_values_mean':float(g.unique_value_count.mean()),'repeated_word_mean':float(g.repeated_32bit_fraction.mean()),
                    'delta_abs_mean':float(g.delta_mean_abs.mean())})
            for (source,layer,sample),g in full.groupby(['source_id','layer','sample_id'],sort=False):
                g=g.sort_values('block_index');fit=(g[col]<=width/2).to_numpy();rr=runs(fit)
                for state,length,start in rr:run_rows.append({**common,'codec':codec,'source_id':source,'layer':layer,'sample_id':sample,'fit_half':state,'run_length':length,'start_block':start})
                stay=float(np.mean(fit[1:][fit[:-1]])) if len(fit)>1 and fit[:-1].any() else np.nan
                n11=int(np.sum(fit[:-1]&fit[1:]));n00=int(np.sum(~fit[:-1]&~fit[1:]));n01=int(np.sum(~fit[:-1]&fit[1:]));n10=int(np.sum(fit[:-1]&~fit[1:]))
                fitruns=[l for s,l,a in rr if s];noruns=[l for s,l,a in rr if not s]
                spatial.append({**common,'codec':codec,'source_id':source,'layer':layer,'sample_id':sample,'n':len(fit),
                  'fit_percent':100*float(fit.mean()),'fit_stay_percent':100*stay,'transition_00':n00,'transition_01':n01,'transition_10':n10,'transition_11':n11,
                  'fit_run_p50':quantile(fitruns,50),'fit_run_p99':quantile(fitruns,99),'fit_run_max':max(fitruns,default=0),
                  'nonfit_run_p99':quantile(noruns,99),'nonfit_run_max':max(noruns,default=0)})
                # Aggregate adjacent encoded blocks, not a new codec block width.
                if width==64:
                    x=g[col].to_numpy()
                    for count in (2,4,8):
                        used=len(x)//count*count
                        if not used:continue
                        sums=x[:used].reshape(-1,count).sum(1)
                        groups.append({**common,'codec':codec,'source_id':source,'layer':layer,'sample_id':sample,'group_blocks':count,'groups':len(sums),
                          'mean_bytes':float(sums.mean()),'p95_bytes':quantile(sums,95),'p99_bytes':quantile(sums,99),
                          'max_bytes':int(sums.max()),'half_fit_percent':100*float((sums<=32*count).mean()),'excluded_remainder_blocks':len(x)-used})
            # Associations conditional on exact source structural bins.
            if width==64:
                for feature,edges in [('exact_zero_percentage',[-.001,0,25,50,75,100]),('byte_entropy',[-.001,1,2,3,4,8]),('unique_value_count',[0,1,4,8,16,32,64])]:
                    for interval,g in full.groupby(pd.cut(full[feature],edges),observed=True):
                        structures.append({**common,'codec':codec,'feature':feature,'bin':str(interval),'n':len(g),'fit_half_percent':100*float((g[col]<=32).mean()),'mean_bytes':float(g[col].mean())})
            if manifest['role']=='weights' and width==64:
                train=full[full.block_index%5!=4].copy();test=full[full.block_index%5==4].copy()
                train['fit']=(train[col]<=32).astype(float);truth=(test[col]<=32).to_numpy()
                base=float(train.fit.mean());layer_mean=train.groupby('layer').fit.mean();region_mean=train.assign(region=train.block_index//1024).groupby(['layer','region']).fit.mean()
                for method,pred in [('global',np.repeat(base,len(test))),('layer',test.layer.map(layer_mean).fillna(base).to_numpy()),
                   ('region_1024',np.asarray([region_mean.get((l,i//1024),layer_mean.get(l,base)) for l,i in zip(test.layer,test.block_index)]))]:
                    if len(test):predict.append({**common,'codec':codec,'method':method,'split':'interleaved held-out index % 5 == 4; interpolation in same tensors',**score(truth,pred)})
            if manifest['role']=='activations' and width==64:
                for (layer,tensor,block),g in df.groupby(['layer','tensor','block_index'],sort=False):
                    x=g[col].to_numpy();fit=x<=32
                    stability.append({**common,'codec':codec,'layer':layer,'tensor':tensor,'block_index':block,'n_inputs':len(g),
                     'valid_bytes':int(g.valid_bytes.iloc[0]),'is_tail':bool(g.is_tail.iloc[0]),'mean_bytes':float(x.mean()),'std_bytes':float(x.std(ddof=0)),'p95_bytes':quantile(x,95),'p99_bytes':quantile(x,99),'max_bytes':int(x.max()),
                     'fit_16_probability':float((x<=16).mean()),'fit_32_probability':float(fit.mean()),'fit_64_probability':float((x<=64).mean()),
                     'always_fit_32':bool(fit.all()),'never_fit_32':bool((~fit).all()),'switches_fit_class':bool(fit.any() and (~fit).any()),'range_bytes':int(x.max()-x.min())})
                ids=sorted(full.sample_id.unique());train=full[full.sample_id.isin(ids[:60])];test=full[full.sample_id.isin(ids[60:])]
                means=train.assign(fit=(train[col]<=32).astype(float));base=float(means.fit.mean())
                loc=means.groupby(['tensor','block_index']).fit.mean();lm=means.groupby('tensor').fit.mean()
                for method,pred in [('global',np.repeat(base,len(test))),('layer',test.tensor.map(lm).fillna(base).to_numpy()),
                  ('position',np.asarray([loc.get((t,b),lm.get(t,base)) for t,b in zip(test.tensor,test.block_index)]))]:
                    if len(test):predict.append({**common,'codec':codec,'method':method,'split':'first 60 sorted sample IDs train; remaining 40 test',**score(test[col]<=32,pred)})
        if full.empty:
            print('tail-only population',common['key'],flush=True)
            continue
        diff=full.fpc_bytes.to_numpy()-full.bdi_bytes.to_numpy()
        matched.append({**common,'n':len(diff),'bdi_win_percent':100*float((diff>0).mean()),'fpc_win_percent':100*float((diff<0).mean()),'tie_percent':100*float((diff==0).mean()),
                        'bdi_mean_advantage':float(diff[diff>0].mean()) if (diff>0).any() else 0,'fpc_mean_advantage':float(-diff[diff<0].mean()) if (diff<0).any() else 0})
        if width==64:
            counter=collections.Counter();by_layer={};pairs=0;near_bits=0;near_equal=0;near_low=0
            for s in sources:
                raw=s['source_bytes'];blocks=[raw[i:i+width] for i in range(0,len(raw)-width+1,width)]
                counter.update(blocks);by_layer.setdefault(s['layer'],collections.Counter()).update(blocks)
                stride=max(1,math.ceil(max(0,len(blocks)-1)/1024))
                for i in range(0,len(blocks)-1,stride):
                    h=(int.from_bytes(blocks[i],'little')^int.from_bytes(blocks[i+1],'little')).bit_count()
                    pairs+=1;near_bits+=h;near_equal+=h==0;near_low+=h<=width*8*.05
            within_unique=sum(len(c) for c in by_layer.values());counts=np.asarray(list(counter.values()))
            cross_duplicates=within_unique-len(counter)
            redundancy.append({**common,'n':int(counts.sum()),'unique_blocks':len(counter),'unique_percent':100*len(counter)/counts.sum(),
              'duplicate_occurrences':int(counts.sum()-len(counter)),'duplicate_percent':100*(1-len(counter)/counts.sum()),
              'within_layer_duplicate_occurrences':int(counts.sum()-within_unique),'cross_layer_extra_duplicate_signatures':cross_duplicates,
              'all_zero_blocks':counter.get(bytes(width),0),'all_zero_percent':100*counter.get(bytes(width),0)/counts.sum(),
              'constant_byte_blocks':sum(n for b,n in counter.items() if b==b[:1]*width),'max_multiplicity':int(counts.max()),
              'comparison':'Exact bytes as dict keys; complete blocks only; activations include across-input repetition; no dedup savings claimed'})
            near.append({**common,'pairs':pairs,'mean_normalized_hamming':near_bits/(pairs*width*8) if pairs else None,
              'exact_pair_percent':100*near_equal/pairs if pairs else None,'at_most_5pct_bit_difference_percent':100*near_low/pairs if pairs else None,
              'candidate_rule':'Adjacent complete source blocks; deterministic stride ceil(pairs/1024) per tensor/input; no all-pairs search'})
        print('summarized',common['key'],len(df),flush=True)
    for name,rows in [('physical_sizes',physical),('layers',layers),('worst_blocks',worst),('spatial',spatial),('runs',run_rows),('adjacent_groups',groups),
                       ('redundancy',redundancy),('near_duplicates',near),('activation_stability',stability),('prediction',predict),('structural_bins',structures),('matched_codecs',matched),('experiment_scope',scope),('physical_histograms',histograms),('codec_modes',modes)]:
        pd.DataFrame(rows).to_csv(tables/(name+'.csv'),index=False)
    write_json(OUT/'analysis_manifest.json',dict(status='complete',completed_shards=len(scope),source_blocks=sum(r['blocks'] for r in scope),tables=str(tables),
         primary='complete blocks only; separate unpadded tails; codec output bytes contain no hypothetical deduplication'))

if __name__=='__main__':main()
