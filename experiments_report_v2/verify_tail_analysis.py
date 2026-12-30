"""Independent arithmetic checks of exported tail tables; no compression execution."""
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
import pandas as pd
from tail_analysis import DEST, OUT, GROUP, sha, qtile

def main():
    checks={}
    for path in sorted(DEST.glob('*.parquet')):
        parquet=pd.read_parquet(path);csv=pd.read_csv(path.with_suffix('.csv'))
        pd.testing.assert_frame_equal(parquet,csv,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-10)
        checks[path.stem]=len(parquet)
    hist=pd.read_parquet(DEST/'histograms.parquet');stats=pd.read_parquet(DEST/'percentiles.parquet')
    caps=pd.read_parquet(DEST/'capacity_targets.parquet');worst=pd.read_parquet(DEST/'worst_blocks.parquet')
    modes=pd.read_parquet(DEST/'size_modes.parquet');layers=pd.read_parquet(DEST/'layer_tail_locations.parquet')
    source=pd.read_parquet(DEST/'source_histograms.parquet')
    assert not stats.duplicated(GROUP).any()
    groups={k:g for k,g in hist.groupby(GROUP,sort=False)}
    for r in stats.to_dict('records'):
        key=tuple(r[k] for k in GROUP);g=groups[key].sort_values('compressed_bytes');n=int(g['count'].sum())
        assert r['n']==n and int((g.compressed_bytes*g['count']).sum())==r['encoded_bytes']
        for col,p in [('p50',Fraction(1,2)),('p90',Fraction(9,10)),('p95',Fraction(19,20)),('p99',Fraction(99,100)),('p999',Fraction(999,1000)),('max',Fraction(1,1))]:
            # Fraction-based independent rank calculation and a direct cumulative scan.
            rank=(n*p.numerator+p.denominator-1)//p.denominator
            value=int(g.loc[g['count'].cumsum()>=rank,'compressed_bytes'].iloc[0])
            assert value==r[col],(key,col,value,r[col])
        assert r['max_ties']==int(g.iloc[-1]['count'])
        assert r['payload_bits']+r['metadata_bits']+r['alignment_bits']==8*r['encoded_bytes']
        assert r['compressing_count']+r['equal_source_count']+r['expansion_count']==n
    for r in caps.to_dict('records'):
        g=groups[tuple(r[k] for k in GROUP)];p=Fraction(str(r['target_percent']))/100
        fit=int(g.loc[g.compressed_bytes<=r['capacity_bytes_per_slot'],'count'].sum())
        lower=int(g.loc[g.compressed_bytes<r['capacity_bytes_per_slot'],'count'].sum())
        assert Fraction(fit,r['n'])>=p and Fraction(lower,r['n'])<p
        assert r['overflow_blocks']==r['n']-fit
        assert r['slot_array_plus_split_overflow_bytes']>=r['exact_variable_stream_bytes']
    assert (worst.payload_bits+worst.metadata_bits+worst.alignment_bits==worst.compressed_bytes*8).all()
    assert np.allclose(worst.compression_ratio,worst.original_bytes/worst.compressed_bytes)
    assert np.allclose(worst.expansion_factor,worst.compressed_bytes/worst.original_bytes)
    top=worst[(worst.ranking=='compressed_bytes')&(worst['rank']==1)]
    assert len(top)==len(stats) and (top.compressed_bytes==top['max']).all()
    size_mode=modes.groupby(GROUP+['compressed_bytes'],sort=False)['count'].sum().sort_index()
    pd.testing.assert_series_equal(size_mode,hist.set_index(GROUP+['compressed_bytes'])['count'].sort_index(),check_names=False)
    for name,frame in [('layers',layers),('sources',source)]:
        pd.testing.assert_series_equal(frame.groupby(GROUP)['n' if name=='layers' else 'count'].sum().sort_index(),
                                      stats.set_index(GROUP).n.sort_index(),check_names=False)
    joined=stats.set_index(GROUP)
    for key,g in source.groupby(GROUP,sort=False):
        r=joined.loc[key]
        assert int((g.original_bytes*g['count']).sum())==r.source_bytes
        assert int(g.loc[g.compressed_bytes>g.original_bytes,'count'].sum())==r.expansion_count
        assert np.isclose((g.compressed_bytes/g.original_bytes).max(),r.max_expansion_factor)
    extra=np.where(source.accounting=='framed',7,1)
    assert (source.compressed_bytes<=source.original_bytes+extra).all()
    nonword=source[(source.codec=='fpc')&(source.original_bytes%4!=0)]
    assert (nonword.compressed_bytes==nonword.original_bytes+np.where(nonword.accounting=='framed',7,1)).all()
    for key,g in worst.groupby(GROUP+['ranking'],sort=False):
        g=g.sort_values('rank');assert list(g['rank'])==list(range(1,len(g)+1))
        assert np.all(np.diff(g[key[-1]].to_numpy())<=0)
    assert np.allclose(hist.groupby(GROUP).cdf_percent.max(),100)
    causes=pd.read_parquet(DEST/'tail_causes.parquet')
    expanded=causes[causes.cohort=='expanded_complete'].groupby(GROUP)['count'].sum()
    complete=stats[stats.population=='complete_blocks'].set_index(GROUP)
    assert (expanded.reindex(complete.index,fill_value=0)==complete.expansion_count).all()
    # Resolve the nearest-rank boundary rather than testing the same aggregation again.
    assert qtile(np.array([1,9]),np.array([998,1]),.999)==9
    assert qtile(np.array([1,9]),np.array([999,1]),.999)==1
    manifest=json.loads((OUT/'qa/tail_analysis_validation.json').read_text())
    assert manifest['new_codec_calls']==manifest['new_forward_calls']==0
    for path,digest in manifest['outputs'].items():assert sha(OUT.parent/path)==digest
    scope=pd.read_parquet(DEST/'scope.parquet')
    assert scope.key.nunique()==manifest['configurations']==231
    assert scope.blocks.sum()==manifest['source_blocks']==stats.n.sum()//6
    coverage=pd.read_parquet(DEST/'population_coverage.parquet')
    assert len(coverage)==231*2*3*2 and not coverage.duplicated(GROUP).any()
    assert coverage.available.sum()==len(stats)
    assert (coverage.loc[~coverage.available,'n']==0).all()
    assert coverage.loc[~coverage.available,['p50','p90','p95','p99','p999','max']].isna().all().all()
    result=dict(status='passed',tables=checks,populations=len(stats),capacity_targets=len(caps),
                checks='CSV/Parquet parity; Fraction-based ranks; minimum capacity coverage; exact components; source/layer/mode populations; worst identities/ratios; output hashes; configuration deduplication',new_codec_calls=0,new_forward_calls=0)
    (OUT/'qa/tail_export_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
