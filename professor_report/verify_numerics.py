"""Independent checks of exported coverage and percentile tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
def read(name):return pd.read_csv(OUT/'tables'/f'{name}.csv')

def main():
    d=read('overall_distributions');m=read('model_distributions');c=read('empirical_cdf')
    assert len(d)==54 and len(m)==486
    assert (d[['bin_1','bin_2','bin_3','bin_4','bin_5','bin_6']].to_numpy()>=-1e-10).all()
    assert np.allclose(d[[f'bin_{i}' for i in range(1,7)]].sum(axis=1),100,atol=1e-7)
    checks=0
    for _,q in d.iterrows():
        g=c[(c.role==q.role)&(c.representation==q.representation)&(c.block_size==q.block_size)&(c.codec==q.codec)].sort_values('capacity_bytes')
        assert len(g)==q.block_size+1
        assert np.all(np.diff(g.block_weighted_percent)>=-1e-7)
        assert np.all(np.diff(g.model_balanced_percent)>=-1e-7)
        assert np.isclose(g.block_weighted_percent.iloc[-1],100)
        for p in (50,90,95,99):
            capacity=int(q[f'p{p}']);coverage=float(g[g.capacity_bytes==capacity].block_weighted_percent.iloc[0])
            before=float(g[g.capacity_bytes==capacity-1].block_weighted_percent.iloc[0]) if capacity else 0
            assert coverage>=p-1e-7 and before<p
            checks+=1
        for fraction in (25,50,75,100):
            capacity=int(q.block_size*fraction/100)
            assert np.isclose(q[f'fit_{fraction}'],g[g.capacity_bytes==capacity].block_weighted_percent.iloc[0],atol=1e-7)
            checks+=1
    paired=read('paired_codec_comparison')
    assert np.allclose(paired[['bdi_smaller_percent','fpc_smaller_percent','tie_percent']].sum(axis=1),100)
    smoke=read('phase1_smoke_block_evidence')
    complete=smoke[(smoke.logical_block_bytes==64)&(~smoke.is_tail)]
    counts=complete.groupby(['data_role','representation','codec']).size()
    assert len(counts)==12 and (counts>0).all()
    assert not smoke.duplicated(['block_id','codec']).any()
    assert smoke.round_trip_status.all()
    assert (smoke.canonical_codec_bits==smoke.payload_bits+smoke.metadata_bits).all()
    assert (smoke.canonical_codec_bits+smoke.serialization_wrapper_bits==smoke.total_encoded_bits).all()
    result={'status':'passed','capacity_and_percentile_checks':checks,'overall_configurations':len(d),'model_configurations':len(m),'layer_configurations':len(read('layer_distributions')),'complete_smoke_64B_populations':counts.to_dict()}
    result['complete_smoke_64B_populations']={str(k):int(v) for k,v in result['complete_smoke_64B_populations'].items()}
    (OUT/'qa').mkdir(exist_ok=True)
    (OUT/'qa/numerical_validation.json').write_text(json.dumps(result,indent=2))
    print(f'Passed {checks} independent coverage/percentile checks; all expected populations are present.')

if __name__=='__main__':main()
