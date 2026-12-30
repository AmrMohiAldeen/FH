"""Independent whole-column checks plus source reconstruction of worst identities."""
import functools,json,math
from pathlib import Path
import duckdb,numpy as np,pandas as pd,pyarrow.parquet as pq
from .validated_experiments import OUT
from .validated_codecs import decode_canonical,decode_fallback,encode,canonical_bytes
from .codecs import decode_bdi,decode_fpc
from .phase1_io import write_json
from .util import sha256_file

def main():
    con=duckdb.connect();checks=0;blocks=0;worst=pd.read_csv(OUT/'tables/worst_blocks.csv')
    summary=pd.read_csv(OUT/'tables/physical_sizes.csv');accuracy=[]
    for file in sorted((OUT/'raw').glob('*/manifest.json')):
        m=json.loads(file.read_text())
        if m.get('status')!='complete':continue
        folder=file.parent;path=folder/'blocks.parquet'
        assert sha256_file(path)==m['blocks_sha256'];assert sha256_file(folder/'sources.parquet')==m['sources_sha256'];checks+=2
        con.read_parquet(str(path)).create_view('b',replace=True)
        n=con.execute('SELECT count(*) FROM b').fetchone()[0];assert n==m['blocks'];blocks+=n
        assert con.execute('SELECT count(DISTINCT (source_id,block_index)) FROM b').fetchone()[0]==n
        assert con.execute('SELECT count(*) FROM b WHERE NOT round_trip_verified OR byte_offset != block_index*logical_bytes OR valid_bytes>logical_bytes OR padding_bytes!=0').fetchone()[0]==0;checks+=3
        for c in ('bdi','fpc'):
            sql=f'''SELECT count(*) FROM b WHERE {c}_bytes*8!={c}_payload_bits+{c}_prefix_bits+{c}_selector_bits+{c}_alignment_bits
                  OR {c}_framed_bytes*8!={c}_bytes*8+{c}_wrapper_bits
                  OR octet_length({c}_stream)!={c}_bytes OR octet_length({c}_framed_stream)!={c}_framed_bytes
                  OR octet_length({c}_fallback_stream)!={c}_fallback_bytes OR {c}_fallback_bytes!=least(valid_bytes,{c}_bytes)+1'''
            assert con.execute(sql).fetchone()[0]==0;checks+=1
            for population,predicate in [('complete_blocks','NOT is_tail'),('unpadded_tails','is_tail'),('all_including_unpadded_tails','true')]:
                for acc,col in [('packed',c+'_bytes'),('framed',c+'_framed_bytes'),('fallback',c+'_fallback_bytes')]:
                    selected=summary[(summary.key==m['key'])&(summary.codec==c)&(summary.accounting==acc)&(summary.population==population)]
                    if selected.empty:continue
                    r=selected.iloc[0]
                    q=con.execute(f'SELECT count(*),sum(valid_bytes),sum({col}),quantile_disc({col},.5),quantile_disc({col},.99),max({col}) FROM b WHERE {predicate}').fetchone()
                    for field,value in zip(['n','source_bytes','encoded_bytes','p50','p99','p100'],q):assert abs(float(r[field])-value)<1e-8;checks+=1
        sources={s['source_id']:s for s in pq.read_table(folder/'sources.parquet').to_pylist()}
        for _,w in worst[worst.key==m['key']].iterrows():
            s=sources[int(w.source_id)];offset=int(w.byte_offset);raw=s['source_bytes'][offset:offset+int(w.valid_bytes)]
            row=con.execute('SELECT * FROM b WHERE source_id=? AND block_index=?',[int(w.source_id),int(w.block_index)]).df().iloc[0]
            assert len(raw)==w.valid_bytes and s['tensor']==w.tensor and s['sample_id']==w.sample_id;checks+=1
            for c in ('bdi','fpc'):
                assert decode_canonical(c,bytes(row[c+'_stream']),len(raw))==raw
                assert (decode_bdi if c=='bdi' else decode_fpc)(bytes(row[c+'_framed_stream']))==raw
                assert decode_fallback(c,bytes(row[c+'_fallback_stream']),len(raw))==raw;checks+=3
        print('verified',m['key'],n,flush=True)
    for file in (OUT/'accuracy').glob('*.json'):
        r=json.loads(file.read_text())
        if r.get('status')!='complete':continue
        p=np.load(file.with_name(file.stem+'_predictions.npz'));base=np.load(file.with_name(r['model']+'_fp32_predictions.npz'))
        assert np.array_equal(p['ids'],base['ids']) and np.array_equal(p['labels'],base['labels']);checks+=1
        good=p['predictions']==p['labels'];baseline=base['predictions']==p['labels'];n=len(good)
        assert int(good.sum())==r['correct'] and n==r['n'];assert abs(r['accuracy_percent']-100*good.mean())<1e-9;checks+=2
        lost=int((baseline&~good).sum());gained=int((~baseline&good).sum());discordant=lost+gained
        paired_p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(lost,gained)+1))/2**discordant) if discordant else 1.
        prop=float(good.mean());z=1.96;center=(prop+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(prop*(1-prop)/n+z*z/(4*n*n))/(1+z*z/n)
        accuracy.append({k:r[k] for k in ('model','policy','n','correct','accuracy_percent','accuracy_drop_pp','prediction_agreement_percent','weight_zero_percent','activation_clipped','activation_values')})
        accuracy[-1].update(accuracy_ci95_low=100*(center-half),accuracy_ci95_high=100*(center+half),baseline_correct_now_wrong=lost,baseline_wrong_now_correct=gained,paired_exact_p=paired_p)
    pd.DataFrame(accuracy).to_csv(OUT/'tables/accuracy.csv',index=False)
    full_rows=[]
    for file in (OUT/'accuracy_full_fp32').glob('*_fp32.json'):
        r=json.loads(file.read_text());p=np.load(file.with_name(file.stem+'_predictions.npz'))
        assert r['n']==10000 and np.array_equal(p['ids'],np.arange(10000));checks+=1
        assert int((p['labels']==p['predictions']).sum())==r['correct'];checks+=1
        full_rows.append({k:r[k] for k in ('model','n','correct','accuracy_percent','checkpoint_sha256')})
    pd.DataFrame(full_rows,columns=['model','n','correct','accuracy_percent','checkpoint_sha256']).to_csv(OUT/'tables/accuracy_full_fp32.csv',index=False)
    write_json(OUT/'verification.json',dict(status='passed',checks=checks,source_blocks=blocks,all_block_accounting=True,
       worst_identities_reconstructed=True,emitted_roundtrips='all distinct sources in experiment; worst identities independently decoded',
       legacy_and_smoke='preserved; not inputs to validated physical summaries'))
    print('passed',checks,'checks over',blocks,'source blocks')

if __name__=='__main__':main()
