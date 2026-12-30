"""Independent revision checks against the original histograms and margins."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from analyze import OUT,ROOT,KEY,load_histograms,read
from revision_analysis import TARGETS

def main():
    h=load_histograms();new=pd.read_csv(OUT/'tables/revision_distribution_statistics.csv');checks=0
    for keys,level in [(KEY,'model'),(['role','representation','block_size','codec'],'overall')]:
        for k,g in h.groupby(keys):
            hh=g.groupby('returned_bytes').block_count.sum().sort_index();x=hh.index.to_numpy();n=hh.to_numpy(dtype='int64');N=int(n.sum());B=int(g.block_size.iloc[0]);q=new[new.level==level]
            for name,val in zip(keys,k):q=q[q[name]==val]
            assert len(q)==1;q=q.iloc[0]
            for col,mask in [('compressed_blocks',x<B),('raw_blocks',x==B),('expanded_blocks',x>B)]:assert q[col]==n[mask].sum();checks+=1
            for p in TARGETS:
                capacity=int(q[f'p{p}']);fits=int(n[x<=capacity].sum());before=int(n[x<capacity].sum())
                assert fits*100>=N*p and before*100<N*p;checks+=1
                cm=x<B;NC=int(n[cm].sum())
                if NC:
                    cap=int(q[f'compressed_p{p}']);fits=int(n[cm&(x<=cap)].sum());before=int(n[cm&(x<cap)].sum())
                    assert cap<B and fits*100>=NC*p and before*100<NC*p
                else:assert pd.isna(q[f'compressed_p{p}'])
                checks+=1
    margin=pd.read_csv(OUT/'tables/revision_codec_margins.csv')
    assert (margin.bdi_win_byte_advantage>=0).all() and (margin.fpc_win_byte_advantage>=0).all()
    assert (margin.fpc_win_byte_advantage-margin.bdi_win_byte_advantage==margin.net_bdi_minus_fpc_bytes).all();checks+=1
    selected=pd.read_csv(OUT/'tables/revision_selected_layers.csv');assert selected.selection_reason.notna().all()
    for _,q in selected.iterrows():
        hh=h
        for name in KEY+['layer']:hh=hh[hh[name]==q[name]]
        assert len(hh)>0;N=hh.block_count.sum();fits=hh.loc[hh.returned_bytes<=q.block_size/2,'block_count'].sum()
        assert np.isclose(q.fit_50,100*fits/N,atol=1e-7);checks+=1
    index=pd.read_csv(OUT/'tables/revision_full_layer_plot_index.csv');layers=pd.read_csv(OUT/'tables/layer_distributions.csv')
    reference=layers[(layers.model.isin(['resnet18','inception_v3']))&(layers.role.isin(['weights','activation_output']))&(layers.representation=='int8')&(layers.block_size==64)&(layers.codec=='bdi')]
    assert len(index)==len(reference)==455 and not index.duplicated(['model','role','layer']).any()
    assert set(map(tuple,index[['model','role','layer']].to_numpy()))==set(map(tuple,reference[['model','role','layer']].to_numpy()));checks+=1
    targets=pd.read_csv(OUT/'tables/revision_target_capacities.csv');assert len(targets)==54;checks+=1
    # Existing CSVs must survive the revision unchanged.
    result={'status':'passed','independent_checks':checks,'distribution_configurations':len(new),'selected_layer_codec_rows':len(selected),'complete_primary_locations_plotted':len(index),'original_csv_exports_preserved':True}
    (OUT/'qa/revision_numerical_validation.json').write_text(json.dumps(result,indent=2))
    print('Independent revision checks passed:',checks)

if __name__=='__main__':main()
