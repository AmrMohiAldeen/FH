"""Replay unchanged capped estimators on EXACT new complete-block source bytes."""
import json
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from .validated_experiments import OUT
from .bridge import CompressionBridge
from .phase1_io import write_json
from .util import sha256_file

def main():
    bridge=CompressionBridge();summaries=[];writer=None;checks=0
    dest=OUT/'raw/legacy_replay_blocks.parquet'
    try:
        for file in sorted((OUT/'raw').glob('*_weights_int8_*_64/manifest.json')):
            m=json.loads(file.read_text())
            if m.get('status')!='complete':continue
            folder=file.parent;frame=pq.read_table(folder/'blocks.parquet',columns=['source_id','block_index','byte_offset','is_tail','bdi_bytes','fpc_bytes']).to_pandas()
            sources=pq.read_table(folder/'sources.parquet',columns=['source_id','source_bytes']).to_pylist()
            combined=[]
            for s in sources:
                raw=s['source_bytes'];raw=raw[:len(raw)//64*64]
                if not raw:continue
                result=bridge.compress(raw,64);g=frame[(frame.source_id==s['source_id'])&(~frame.is_tail)].sort_values('block_index').copy()
                assert len(g)==len(result.bdi_sizes) and result.padding_bytes==0;checks+=1
                g['legacy_bdi_bytes']=result.bdi_sizes.astype('int64');g['legacy_fpc_bytes']=result.fpc_sizes.astype('int64');g['key']=m['key'];combined.append(g)
                for index in sorted(set([0,len(g)-1,len(g)//2])):
                    block=raw[index*64:(index+1)*64]
                    assert bridge.direct_one(block,64,1)==int(result.bdi_sizes[index])
                    assert bridge.direct_one(block,64,2)==int(result.fpc_sizes[index]);checks+=2
            data=pd.concat(combined,ignore_index=True);table=pa.Table.from_pandas(data,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(dest,table.schema,compression='zstd')
            writer.write_table(table)
            for codec in ('bdi','fpc'):
                new=data[codec+'_bytes'].to_numpy();old=data['legacy_'+codec+'_bytes'].to_numpy()
                summaries.append(dict(model=m['model'],policy=m['policy'],codec=codec,n=len(data),
                  legacy_half_fit_percent=100*float((old<=32).mean()),packed_half_fit_percent=100*float((new<=32).mean()),
                  legacy_bytes=int(old.sum()),packed_bytes=int(new.sum()),legacy_compress_percent=100*float((old<64).mean()),
                  packed_compress_percent=100*float((new<64).mean()),new_smaller_percent=100*float((new<old).mean()),
                  new_equal_percent=100*float((new==old).mean()),new_larger_percent=100*float((new>old).mean())))
            print('matched replay',m['key'],len(data),flush=True)
    finally:
        if writer:writer.close()
    pd.DataFrame(summaries).to_csv(OUT/'tables/legacy_same_source.csv',index=False)
    write_json(OUT/'legacy_replay_validation.json',dict(status='passed',checks=checks,source='identical represented complete 64 B source bytes; tails excluded',
        original_outputs_modified=False,bridge_library_sha256=sha256_file(bridge.library_path),rows=len(summaries),blocks_sha256=sha256_file(dest)))

if __name__=='__main__':main()
