"""Resumable complete-tensor experiments reusing Phase 1 models and codecs.

Each shard is a complete model/role/policy/width population, or an explicitly
selected set of complete activation tensors. No source prefixes are truncated.
Byte-identical inputs share encoded streams, not observations or storage savings.
Every distinct source is decoded; inverse-map bytes are verified before reuse.
"""
import argparse,collections,functools,json,time,traceback
from pathlib import Path
import numpy as np,pandas as pd,torch,pyarrow as pa,pyarrow.parquet as pq
from . import validated_codecs as vc,codecs
from .models import load_model,iter_weight_parameters
from .quantization import represent_tensor
from .accuracy_validation import quantized_weight,training_calibration,calibrate
from .activations import CIFAR10TestDataset,DEFAULT_CIFAR_ROOT,select_sample_indices
from .hooks import ActivationHookManager
from .layer_metadata import weight_module_metadata
from .phase1_metrics import structural_metrics
from .phase1_io import write_json
from .util import sha256_file

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Results3/validated_20261014'
WIDTHS=(16,32,64,128,256,512)

def measured_structure(raw, rep):
    """Only the six recorded metrics; avoid calculating unused structural features."""
    byte_values = np.frombuffer(raw, dtype=np.uint8)
    counts = np.bincount(byte_values, minlength=256)
    probabilities = counts[counts > 0].astype(np.float64) / len(raw) if raw else np.array([])
    row = dict(byte_entropy=float(-(probabilities * np.log2(probabilities)).sum()),
               exact_zero_percentage=None, unique_value_count=None,
               repeated_32bit_fraction=None, delta_mean_abs=None, fraction_delta_fits_int8=None)
    if raw and len(raw) % 4 == 0:
        _, repetitions = np.unique(np.frombuffer(raw, dtype='V4'), return_counts=True)
        row['repeated_32bit_fraction'] = float(repetitions[repetitions > 1].sum() / repetitions.sum())
    dtype = {'fp32':'<f4', 'int32':'<i4', 'int16':'<i2', 'int8':'i1'}[rep]
    if raw and len(raw) % np.dtype(dtype).itemsize == 0:
        values = np.frombuffer(raw, dtype=dtype)
        row['exact_zero_percentage'] = 100.0 * int(np.count_nonzero(values == 0)) / len(values)
        row['unique_value_count'] = int(np.unique(values).size)
        if len(values) >= 2:
            if rep != 'fp32':
                delta = np.diff(values.astype(np.int64))
                row['delta_mean_abs'] = float(np.abs(delta).sum() / len(delta))
                row['fraction_delta_fits_int8'] = float(np.mean((delta >= -128) & (delta <= 127)))
            elif np.isfinite(values).all():
                delta = np.diff(values.astype(np.float64))
                if np.isfinite(delta).all():
                    row['delta_mean_abs'] = float(np.abs(delta).mean())
    return row

@functools.lru_cache(maxsize=32768)
def measured(raw,rep):
    row=measured_structure(raw,rep)
    row.update(all_zero=not any(raw),constant_byte=bool(raw) and raw==raw[:1]*len(raw))
    for codec in ('bdi','fpc'):
        e=vc.encode(codec,raw);packed=vc.canonical_bytes(e);fallback=vc.fallback_bytes(raw,packed)
        assert codecs.decode(e)==raw
        assert vc.decode_canonical(codec,packed,len(raw))==raw
        assert vc.decode_fallback(codec,fallback,len(raw))==raw
        row.update({codec+'_bytes':len(packed),codec+'_framed_bytes':len(e.encoded),
          codec+'_fallback_bytes':len(fallback),codec+'_mode':e.selected_mode,
          codec+'_payload_bits':e.payload_bits,codec+'_prefix_bits':e.mode_or_prefix_bits,
          codec+'_selector_bits':e.base_selector_bits,codec+'_alignment_bits':e.alignment_padding_bits,
          codec+'_wrapper_bits':e.serialization_wrapper_bits,
          codec+'_stream':packed,codec+'_framed_stream':e.encoded,codec+'_fallback_stream':fallback})
        if codec=='fpc':row.update({k:int(v) for k,v in e.details.items()})
    row['round_trip_verified']=True
    return row

def quantify(raw,rep,width):
    full=len(raw)//width;tail=len(raw)%width
    chunks=np.frombuffer(raw[:full*width],dtype=np.dtype(f'V{width}'))
    unique,inverse=np.unique(chunks,return_inverse=True)
    if tail:
        # Keep tails unpadded and distinct from the complete block population.
        uniques=[x.tobytes() for x in unique]+[raw[full*width:]]
        inverse=np.concatenate([inverse,[len(unique)]])
    else:uniques=[x.tobytes() for x in unique]
    stats=[measured(x,rep) for x in uniques]
    # np.unique's inverse map is additionally checked byte-for-byte as a matrix.
    if full:assert np.array_equal(unique[inverse[:full]],chunks)
    frame=pd.DataFrame(stats).iloc[inverse].reset_index(drop=True)
    # Tail-only tensors can make a metric entirely null. Keep a stable nullable
    # numeric schema instead of letting Arrow infer its special null type.
    for name in ('exact_zero_percentage','repeated_32bit_fraction','delta_mean_abs','fraction_delta_fits_int8','byte_entropy'):
        frame[name]=pd.to_numeric(frame[name],errors='coerce').astype('float64')
    frame['block_index']=np.arange(len(inverse));frame['byte_offset']=frame.block_index*width
    frame['valid_bytes']=width
    if tail:frame.loc[len(frame)-1,'valid_bytes']=tail
    frame['padding_bytes']=0;frame['is_tail']=frame.valid_bytes!=width
    # Preserve padded-tail alternatives without merging them into primary results.
    frame['padded_bdi_bytes']=frame.bdi_bytes;frame['padded_fpc_bytes']=frame.fpc_bytes
    if tail:
        padded=measured(raw[full*width:]+bytes(width-tail),rep)
        frame.loc[len(frame)-1,'padded_bdi_bytes']=padded['bdi_bytes']
        frame.loc[len(frame)-1,'padded_fpc_bytes']=padded['fpc_bytes']
    return frame

def represented_weights(model,rep,policy,include_scales=False):
    for i,(name,tensor) in enumerate(iter_weight_parameters(model)):
        metadata=weight_module_metadata(model,name)
        delta_count=0;delta_bytes=b''
        if policy=='channel' and tensor.ndim>=2:
            codes,delta,_=quantized_weight(tensor,8,True);raw=codes.numpy().tobytes();delta_count=delta.numel()
            if include_scales:delta_bytes=delta.reshape(-1).numpy().astype('<f8',copy=False).tobytes()
        elif policy=='channel':
            raw=represent_tensor(tensor,'fp32').bytes;delta_count=0
        else:
            represented=represent_tensor(tensor,rep);raw=represented.bytes
            delta_count=0 if rep=='fp32' else 1
            if include_scales and delta_count:delta_bytes=np.asarray([represented.delta],dtype='<f8').tobytes()
        actual_rep='fp32' if policy=='channel' and tensor.ndim<2 else rep
        record=dict(layer_index=i,layer=metadata.module_name,layer_type=metadata.module_type,
           tensor=name,shape=json.dumps(list(tensor.shape)),sample_id=-1,representation=actual_rep,
           policy=policy,delta_count=delta_count,source=raw)
        if include_scales:record['delta_bytes']=delta_bytes
        yield record

def shard(model_key,role,rep,policy,width,records,metadata):
    key=f'{model_key}_{role}_{rep}_{policy}_{width}'
    dest=OUT/'raw'/key;done=dest/'manifest.json'
    if done.exists() and json.loads(done.read_text()).get('status')=='complete':
        previous=json.loads(done.read_text())
        config_keys=('checkpoint_sha256','sample_ids','n_inputs','seed','dataset_sha256','calibration','extra_layers')
        old_config={k:previous['metadata'].get(k,[] if k=='extra_layers' else None) for k in config_keys}
        new_config={k:metadata.get(k,[] if k=='extra_layers' else None) for k in config_keys}
        if old_config!=new_config or previous['implementation']!=vc.IMPLEMENTATION:
            raise ValueError(f'Completed shard configuration differs: {key}. Use a new --output directory.')
        print('reuse',key,flush=True);return
    dest.mkdir(parents=True,exist_ok=True);writer=None;sources=[];rows=0;started=time.perf_counter()
    write_json(done,dict(status='incomplete',key=key,metadata=metadata))
    try:
        for source_id,record in enumerate(records):
            raw=record['source'];actual_rep=record['representation'];frame=quantify(raw,actual_rep,width)
            frame['source_id']=source_id;frame['model']=model_key;frame['role']=role
            frame['logical_bytes']=width;frame['representation']=actual_rep;frame['experiment_representation']=rep
            for c in ('layer_index','layer','layer_type','tensor','sample_id','policy'):frame[c]=record[c]
            frame['source_sha256']=__import__('hashlib').sha256(raw).hexdigest()
            sources.append({**record,'source_id':source_id,'source_bytes':raw})
            del sources[-1]['source']
            table=pa.Table.from_pandas(frame,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(dest/'blocks.partial.parquet',table.schema,compression='zstd')
            writer.write_table(table);rows+=len(frame)
            if source_id%20==0:print(key,'tensor',source_id,'blocks',rows,'seconds',round(time.perf_counter()-started),flush=True)
        if writer is not None:writer.close();writer=None
        if not rows:raise ValueError('empty experiment shard')
        pq.write_table(pa.Table.from_pylist(sources),dest/'sources.parquet',compression='zstd')
        (dest/'blocks.partial.parquet').replace(dest/'blocks.parquet')
        write_json(done,dict(status='complete',key=key,metadata=metadata,model=model_key,role=role,
             representation=rep,policy=policy,logical_bytes=width,sources=len(sources),blocks=rows,
             source_bytes=sum(len(r['source_bytes']) for r in sources),elapsed_seconds=time.perf_counter()-started,
             implementation=vc.IMPLEMENTATION,code_sha256=sha256_file(Path(vc.__file__)),
             blocks_sha256=sha256_file(dest/'blocks.parquet'),sources_sha256=sha256_file(dest/'sources.parquet'),
             rounding='ties to even',tail_policy='unpadded; padded-tail codec alternative recorded separately',
             scale_directory_bytes=sum(r.get('delta_count',0)*8 for r in sources),
             round_trip='All distinct bytes decoded in three emitted formats; inverse-map byte equality verifies reuse',
             layout='Each tensor separately, contiguous C order, little endian; tensor offsets are not physical addresses'))
    except BaseException as exc:
        if writer:writer.close()
        write_json(done,dict(status='incomplete',key=key,error=str(exc),traceback=traceback.format_exc()))
        raise

def weights(args):
    for key in args.models.split(','):
        model,_,path=load_model(key)
        meta=dict(checkpoint_sha256=sha256_file(path),scope='all parameters whose last path component is weight',
                  bias_and_buffers='excluded; directory/shape metadata external')
        for rep in args.representations.split(','):
            for width in args.widths:
                shard(key,'weights',rep,'dynamic',width,represented_weights(model,rep,'dynamic'),meta)
        if args.channel:
            shard(key,'weights','int8','channel',64,represented_weights(model,'int8','channel'),meta)
        del model;measured.cache_clear()

def activations(args):
    dataset=CIFAR10TestDataset(DEFAULT_CIFAR_ROOT);ids=select_sample_indices(len(dataset),100,0)
    training,train_manifest=training_calibration(DEFAULT_CIFAR_ROOT,128,37)
    for key in args.models.split(','):
        model,_,path=load_model(key)
        extra_layers=set(getattr(args,'activation_extra_layer',[]) or [])
        act_policy='fixed_train_calibration_latebn' if extra_layers else 'fixed_train_calibration'
        sourcefile=OUT/'activation_sources'/f'{key}{"_extra" if extra_layers else ""}.parquet';sourcefile.parent.mkdir(parents=True,exist_ok=True)
        if sourcefile.exists():
            records=pq.read_table(sourcefile).to_pylist()
            if set(r['representation'] for r in records)!=set(args.representations.split(',')) or set(r['sample_id'] for r in records)!=set(ids):
                raise ValueError('Cached activation selection differs; use a new --output directory')
            if extra_layers and not extra_layers.issubset({r['layer'] for r in records}):
                raise ValueError('Cached activation layers differ; use a new --output directory')
        else:
            maximum=calibrate(model,training,16)
            records=[];signatures={};accepted_by_sample=collections.defaultdict(list)
            def collect(c):
                if c.tensor_role!='output' or (c.tensor.numel()>4096 and c.metadata.module_name not in extra_layers) or not c.tensor.is_floating_point():return
                identity=(c.module_order,c.metadata.module_name,c.invocation_index,c.tensor_index)
                accepted_by_sample[c.sample_index].append((identity,tuple(c.tensor.shape)))
                for rep in args.representations.split(','):
                    if rep!='fp32' and c.metadata.module_name not in maximum:
                        raise ValueError(f'Missing frozen training calibration for {c.metadata.module_name}; dynamic test-time fallback is forbidden')
                    represented=represent_tensor(c.tensor,rep,calibration_max_abs=maximum.get(c.metadata.module_name))
                    records.append(dict(layer_index=c.module_order,layer=c.metadata.module_name,layer_type=c.metadata.module_type,
                      tensor=f'{c.metadata.module_name}/inv={c.invocation_index}/output={c.tensor_index}',
                      shape=json.dumps(list(c.tensor.shape)),sample_id=c.sample_index,representation=rep,policy=act_policy,
                      delta_count=0 if rep=='fp32' else 1,source=represented.bytes))
            with ActivationHookManager(model,collect) as hooks,torch.inference_mode():
                for i in ids:
                    hooks.sample_index=i;model(dataset[i][0].unsqueeze(0))
            for sample_id in ids:assert accepted_by_sample[sample_id]==accepted_by_sample[ids[0]]
            pq.write_table(pa.Table.from_pylist(records),sourcefile,compression='zstd')
        metadata=dict(checkpoint_sha256=sha256_file(path),sample_ids=ids,n_inputs=100,seed=0,
          calibration=train_manifest,dataset_sha256=sha256_file(dataset.batch_file),scope='all hooked output tensors with <=4096 elements plus explicitly named extra layers, complete tensors',extra_layers=sorted(extra_layers),
          tensor_selection='FP32-forward shapes; no prefix truncation',forward='FP32; represented post hoc with frozen training calibration; not quantized-network activations')
        for rep in args.representations.split(','):
            selected=[r for r in records if r['representation']==rep]
            for width in args.widths:shard(key,'activations',rep,act_policy,width,selected,metadata)
        del model;measured.cache_clear()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',default='mobilenet_v4,cct');p.add_argument('--role',choices=['weights','activations'],default='weights')
    p.add_argument('--representations',default='fp32,int16,int8');p.add_argument('--widths',type=lambda x:[int(i) for i in x.split(',')],default=list(WIDTHS))
    p.add_argument('--channel',action='store_true');p.add_argument('--threads',type=int,default=2)
    p.add_argument('--activation-extra-layer',action='append',default=[])
    p.add_argument('--output',type=Path,default=OUT)
    args=p.parse_args();torch.set_num_threads(args.threads);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    OUT=args.output.resolve()
    (weights if args.role=='weights' else activations)(args)
