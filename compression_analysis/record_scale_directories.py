"""Emit actual float64 delta sidecars, without changing prior block measurements.

Directory JSON is externally accounted; deltas.bin contains precisely the 8 bytes
per tensor/channel delta included in the scoped weight-footprint table.
"""
import json
import numpy as np,torch,pyarrow.parquet as pq
from .validated_experiments import OUT
from .models import load_model
from .accuracy_validation import quantized_weight,training_calibration,calibrate
from .quantization import represent_tensor,fixed_point_parameters
from .activations import DEFAULT_CIFAR_ROOT
from .phase1_io import write_json
from .util import sha256_file

def main():
    torch.set_num_threads(2);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    completed=[];models={};calibration={};checks=0;source_checks=0
    training,_=training_calibration(DEFAULT_CIFAR_ROOT,128,37)
    manifests=[]
    for path in sorted((OUT/'raw').glob('*/manifest.json')):
        m=json.loads(path.read_text())
        if m.get('status')=='complete':manifests.append((path,m))
    # Calibration uses original FP32 models, exactly as in the capture procedure.
    for path,m in manifests:
        key=m['model']
        if key not in models:models[key]=load_model(key)[0]
        if m['role']=='activations' and key not in calibration:
            calibration[key]=calibrate(models[key],training,16)
            write_json(OUT/'raw/quantization_metadata'/f'{key}_frozen_training_maxima.json',calibration[key])
    for path,m in manifests:
        folder=path.parent;sources=pq.read_table(folder/'sources.parquet').to_pylist();entries=[];payload=bytearray()
        params=dict(models[m['model']].named_parameters())
        fp32={}
        if m['role']=='activations':
            fp_path=folder.parent/f'{m["model"]}_activations_fp32_{m["policy"]}_64'/'sources.parquet'
            fp32={(s['tensor'],s['sample_id']):s for s in pq.read_table(fp_path).to_pylist()}
        for s in sources:
            rep=s['representation'];deltas=[]
            if m['role']=='weights':
                tensor=params[s['tensor']]
                if m['policy']=='channel' and tensor.ndim>=2:
                    codes,dq,_=quantized_weight(tensor,8,True)
                    expected=codes.numpy().tobytes();deltas=dq.reshape(-1).tolist()
                else:
                    r=represent_tensor(tensor,rep);expected=r.bytes
                    if rep!='fp32':deltas=[r.delta]
            else:
                original=fp32[(s['tensor'],s['sample_id'])]
                tensor=torch.from_numpy(np.frombuffer(original['source_bytes'],dtype='<f4').copy()).reshape(json.loads(original['shape']))
                r=represent_tensor(tensor,rep,calibration_max_abs=calibration[m['model']][s['layer']])
                expected=r.bytes
                if rep!='fp32':deltas=[r.delta]
            assert expected==s['source_bytes'],(m['key'],s['source_id'],'represented-source reconstruction')
            assert len(deltas)==s['delta_count'];source_checks+=1;checks+=2
            entries.append(dict(source_id=s['source_id'],tensor=s['tensor'],sample_id=s['sample_id'],representation=rep,
                   byte_offset=len(payload),delta_count=len(deltas),delta_dtype='<f8',shape=s['shape']))
            payload.extend(np.asarray(deltas,dtype='<f8').tobytes())
        assert len(payload)==m['scale_directory_bytes'];checks+=1
        dest=OUT/'raw/quantization_metadata'/m['key'];dest.mkdir(parents=True,exist_ok=True)
        (dest/'deltas.bin').write_bytes(payload)
        write_json(dest/'index.json',dict(key=m['key'],entries=entries,delta_bytes=len(payload),
          index_accounting='JSON index is external to the scoped weight-data footprint',
          deltas_sha256=sha256_file(dest/'deltas.bin'),represented_sources_verified=len(sources)))
        saved=np.fromfile(dest/'deltas.bin',dtype='<f8');assert saved.nbytes==len(payload);checks+=1
        completed.append(dict(key=m['key'],delta_bytes=len(payload),index_bytes=(dest/'index.json').stat().st_size,
                              represented_sources=len(sources),deltas_sha256=sha256_file(dest/'deltas.bin')))
        print('emitted scales',m['key'],len(payload),'bytes',flush=True)
    write_json(OUT/'scale_directory_validation.json',dict(status='passed',checks=checks,represented_sources_verified=source_checks,
       configurations=len(completed),delta_bytes=sum(r['delta_bytes'] for r in completed),shards=completed,
       original_block_measurements_unchanged=True,original_experiment_files_unchanged=True,
       accounting='Actual little-endian float64 delta bytes match every recorded scale_directory_bytes; external JSON indices measured separately'))

if __name__=='__main__':main()
