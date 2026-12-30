"""Independently verify saved width sweeps without rerunning codec experiments."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from contextlib import redirect_stdout
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from . import validated_codecs as vc
from . import codecs
from .models import load_model
from .util import sha256_file
from .weight_width_sweep import DEFAULT_OUTPUT, atomic_json, read_json, validate_legacy
from . import weight_width_sweep as sweep


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_resume(output):
    """Run the real command with source generation and encoding forbidden."""
    check(read_json(output/'status.json')['status']=='complete','Resume audit needs a completed sweep')
    original_argv=sys.argv
    execution=output/'execution_latest.json'
    before=execution.read_bytes() if execution.exists() else None
    plan=read_json(output/'plan.json')
    models=','.join(dict.fromkeys(item['model'] for item in plan['items']))
    widths=','.join(str(v) for v in dict.fromkeys(item['logical_bytes'] for item in plan['items']))
    try:
        sys.argv=['weight_width_sweep','--output',str(output),'--models',models,'--widths',widths]
        with (output/'resume_verification.log').open('w',encoding='utf-8') as log, redirect_stdout(log), \
             patch.object(sweep.width_native,'quantify',side_effect=AssertionError('Unexpected re-encoding')), \
             patch.object(sweep.ve,'quantify',side_effect=AssertionError('Unexpected reference re-encoding')), \
             patch.object(sweep,'load_model',side_effect=AssertionError('Unexpected source regeneration')), \
             patch.object(sweep,'compute_part',side_effect=AssertionError('Unexpected submitted codec task')):
            sweep.main()
    finally:
        sys.argv=original_argv
    check((execution.read_bytes() if execution.exists() else None)==before,'Resume changed execution history')
    atomic_json(output/'resume_verification.json',dict(status='passed',
        actual_sweep_command_rerun=True,encoder_calls=0,source_regenerations=0,submitted_codec_tasks=0,
        guarantee='Actual sweep rerun completed with both encoders, source generation and codec task submission mocked to raise; execution history unchanged.'))
    print('Resume audit passed: zero encoder calls, zero source regeneration, zero submitted codec tasks',flush=True)


def verify(output):
    plan = read_json(output/'plan.json')
    status = read_json(output/'status.json')
    check(status['status']=='complete','Sweep is not complete')
    scope = pd.read_csv(output/'tables/experiment_scope.csv')
    summary = pd.read_csv(output/'tables/physical_sizes.csv')
    check(set(scope.key)=={i['key'] for i in plan['items']},'Missing or extra configurations')
    check(not scope.key.duplicated().any(),'Repeated configurations in scope')
    checks = dict(configurations=0,prior_references=0,new_partitions=0,block_rows=0,
                  source_reconstructions=0,independent_stream_decodes=0,accounting_values=0)
    torch.set_num_threads(1)
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    sources_by_key = {}
    for model_key in dict.fromkeys(i['model'] for i in plan['items']):
        markers=sorted((output/'sources').glob(model_key+'_*/manifest.json'))
        if not markers:
            continue  # Entirely reused model: its prior data is verified below.
        model,_,checkpoint = load_model(model_key)
        params = dict(model.named_parameters())
        for marker in markers:
            manifest = read_json(marker)
            check(sha256_file(checkpoint)==manifest['config']['checkpoint_sha256'],'Checkpoint hash changed')
            for file,h in manifest['files'].items():
                check(sha256_file(marker.parent/file)==h,f'Source-cache hash: {marker.parent/file}')
            records = pq.read_table(marker.parent/'sources.parquet').to_pylist()
            index = read_json(marker.parent/'scale_index.json')
            scales = (marker.parent/'deltas.bin').read_bytes()
            entries = {e['source_id']:e for e in index['entries']}
            check({r['tensor'] for r in records}=={n for n in params if n.rsplit('.',1)[-1]=='weight'},'Weight population incomplete')
            for r in records:
                check(hashlib.sha256(r['source_bytes']).hexdigest()==r['source_sha256'],'Saved source hash')
                original = params[r['tensor']].detach().cpu().numpy()
                entry = entries[r['source_id']]
                check(entry['delta_count']==r['delta_count'],'Delta count mismatch')
                if r['representation']=='fp32':
                    expected = original.astype('<f4').tobytes()
                else:
                    offset=entry['byte_offset'];count=entry['delta_count']
                    delta=np.frombuffer(scales[offset:offset+count*8],dtype='<f8')
                    check(np.all(delta>0),'Invalid quantization scale')
                    if manifest['config']['policy']=='channel':
                        delta=delta.reshape((-1,)+(1,)*(original.ndim-1))
                    bits=int(r['representation'][3:]);dtype='<i2' if bits==16 else 'i1'
                    expected=np.clip(np.rint(original.astype(np.float64)/delta),-(1<<(bits-1)),(1<<(bits-1))-1).astype(dtype).tobytes()
                check(expected==r['source_bytes'],f'Source reconstruction: {r["tensor"]}')
                checks['source_reconstructions']+=1
            sources_by_key[marker.parent.name]=marker.parent/'sources.parquet'
            del records
        del model,params
    active_source_key=None;records=None
    for item in plan['items']:
        checks['configurations']+=1
        width=item['logical_bytes']
        if 'reuse_manifest' in item:
            path=Path(item['reuse_manifest'])
            check(sha256_file(path)==item['reuse_manifest_sha256'],'Original manifest changed')
            check(validate_legacy(path,item) is not None,'Invalid prior reference')
            check(not (output/'raw'/item['key']).exists(),'Prior experiment was copied or recomputed')
            checks['prior_references']+=1
            continue
        folder=output/'raw'/item['key'];manifest=read_json(folder/'manifest.json')
        cache_key=f"{item['model']}_{item['representation']}_{item['policy']}"
        if active_source_key!=cache_key:
            records=None
            records=pq.read_table(sources_by_key[cache_key]).to_pylist()
            active_source_key=cache_key
        sources={r['source_id']:r for r in records}
        expected_blocks=sum(math.ceil(len(r['source_bytes'])/width) for r in records)
        check(expected_blocks==manifest['blocks'],'Configuration block population')
        counts={};intervals={};local_hist={};source_bytes=0;row_count=0
        for part in manifest['partitions']:
            path=folder/'parts'/part['file']
            check(sha256_file(path)==part['sha256'],f'Partition hash: {path}')
            saved=read_json(path.with_suffix('.json'));identity=saved['identity']
            columns=['source_id','source_sha256','byte_offset','block_index','valid_bytes','is_tail','round_trip_verified']
            columns += [codec+suffix for codec in ('bdi','fpc') for suffix in
                        ('_bytes','_framed_bytes','_fallback_bytes','_payload_bits','_prefix_bits','_selector_bits',
                         '_alignment_bits','_wrapper_bits','_stream','_framed_stream','_fallback_stream')]
            frame=pq.read_table(path,columns=columns,use_threads=False).to_pandas()
            r=sources[identity['source_id']];raw=r['source_bytes']
            start=identity['byte_offset'];end=start+identity['valid_bytes']
            check(hashlib.sha256(raw[start:end]).hexdigest()==identity['chunk_sha256'],'Chunk source hash')
            check(identity['source_sha256']==r['source_sha256'],'Partition source identity')
            check(frame.source_id.eq(r['source_id']).all(),'Row source identity')
            check(frame.source_sha256.eq(r['source_sha256']).all(),'Row source hash')
            check(frame.round_trip_verified.all(),'Unverified block')
            check(frame.byte_offset.tolist()==list(range(start,end,width)),'Block ordering/offsets')
            check(np.array_equal(frame.block_index.to_numpy(),frame.byte_offset.to_numpy()//width),'Block indices')
            valid=np.minimum(width,end-frame.byte_offset.to_numpy())
            check(np.array_equal(frame.valid_bytes.to_numpy(),valid),'Unpadded source lengths')
            check(np.array_equal(frame.is_tail.to_numpy(),valid!=width),'Tail flags')
            intervals.setdefault(r['source_id'],[]).append((start,end))
            source_bytes+=int(valid.sum());row_count+=len(frame)
            for codec in ('bdi','fpc'):
                packed=frame[codec+'_bytes'].to_numpy()
                fields=[codec+s for s in ('_payload_bits','_prefix_bits','_selector_bits','_alignment_bits')]
                total=frame[fields].sum(axis=1).to_numpy()
                check(np.array_equal(packed*8,total),'Packed bit accounting')
                check(np.array_equal(frame[codec+'_framed_bytes'].to_numpy()*8,total+frame[codec+'_wrapper_bits'].to_numpy()),'Frame bit accounting')
                check(np.array_equal(frame[codec+'_fallback_bytes'].to_numpy(),1+np.minimum(valid,packed)),'Fallback accounting')
                for suffix in ('_stream','_framed_stream','_fallback_stream'):
                    length_column=codec+suffix.replace('_stream','_bytes')
                    check(np.array_equal(frame[codec+suffix].map(len),frame[length_column]),'Emitted stream length')
                checks['accounting_values']+=len(frame)*6
                for population,selection in [('complete_blocks',~frame.is_tail),('unpadded_tails',frame.is_tail)]:
                    data=frame[selection]
                    for accounting,suffix in [('packed','_bytes'),('framed','_framed_bytes'),('fallback','_fallback_bytes')]:
                        key=(population,codec,accounting)
                        histogram={int(k):int(v) for k,v in data[codec+suffix].value_counts().items()}
                        local_hist.setdefault(key,Counter()).update(histogram)
                        combined=('all_including_unpadded_tails',codec,accounting)
                        local_hist.setdefault(combined,Counter()).update(histogram)
                # Deterministic independent Python decodes at edges and throughout each partition.
                indices=np.unique(np.linspace(0,len(frame)-1,min(7,len(frame)),dtype=int))
                for idx in indices:
                    row=frame.iloc[int(idx)];offset=int(row.byte_offset);length=int(row.valid_bytes)
                    block=raw[offset:offset+length]
                    check(vc.decode_canonical(codec,row[codec+'_stream'],length)==block,'Independent packed decode')
                    decoder=codecs.decode_bdi if codec=='bdi' else codecs.decode_fpc
                    check(decoder(row[codec+'_framed_stream'])==block,'Independent framed decode')
                    check(vc.decode_fallback(codec,row[codec+'_fallback_stream'],length)==block,'Independent fallback decode')
                    checks['independent_stream_decodes']+=3
            checks['new_partitions']+=1;checks['block_rows']+=len(frame)
        check(row_count==expected_blocks,'Duplicate or missing block rows')
        check(source_bytes==manifest['source_bytes'],'Source-byte total')
        for source_id,r in sources.items():
            previous=0
            for start,end in sorted(intervals[source_id]):
                check(start==previous,'Source intervals overlap or have gaps');previous=end
            check(previous==len(r['source_bytes']),'Missing source suffix')
        for (population,codec,accounting),hist in local_hist.items():
            if not hist:
                continue
            result=summary[(summary.key==item['key'])&(summary.population==population)&(summary.codec==codec)&(summary.accounting==accounting)]
            check(len(result)==1,'Summary row missing or duplicated');row=result.iloc[0]
            n=sum(hist.values());encoded=sum(k*v for k,v in hist.items())
            check(n==row.n and encoded==row.encoded_bytes,'Independent histogram totals')
            for p in (50,90,95,99,100):
                rank=max(1,math.ceil(n*p/100));seen=0
                for size,count in sorted(hist.items()):
                    seen+=count
                    if seen>=rank:
                        check(size==row['p'+str(p)],'Independent nearest-rank quantile');break
        print('verified',item['key'],row_count,flush=True)
    atomic_json(output/'verification.json',dict(status='passed',**checks,
        full_distinct_block_verification='The producing encoder (initial Python or native bulk backend) independently decodes all three emitted formats for every distinct block; repeated bytes use a verified inverse map.',
        independent_python_decode_rule='Up to seven uniformly spaced block rows per partition and codec, in each of three formats.',
        prior_data='Referenced manifests and Parquet hashes rechecked; completed prior populations were not recomputed.'))
    print(read_json(output/'verification.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--resume-only',action='store_true')
    args=parser.parse_args()
    if args.resume_only:
        verify_resume(args.output.resolve())
    else:
        verify(args.output.resolve())
