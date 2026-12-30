"""Reproducible executable quantization simulations; no native integer claim."""
import argparse,copy,json,pickle,time
from pathlib import Path
import numpy as np
import torch
from .activations import CIFAR10TestDataset,DEFAULT_CIFAR_ROOT,select_sample_indices
from .models import load_model,iter_weight_parameters
from .quantization import represent_tensor,fixed_point_parameters
from .layer_metadata import should_hook_module
from .util import sha256_file
from .phase1_io import write_json

POLICIES=('fp32','dynamic_w16','dynamic_w8','channel_w8','dynamic_wa16','dynamic_wa8','channel_wa8')

def quantized_weight(tensor,bits,channel=False):
    """Return integer codes, broadcast delta, dequantized values; axis 0 per channel."""
    source=tensor.detach().double()
    if channel and source.ndim>=2:
        axes=tuple(range(1,source.ndim));maximum=source.abs().amax(dim=axes,keepdim=True)
        delta=torch.pow(2.,torch.ceil(torch.log2(maximum+1e-12))-(bits-1))
    else:
        _,d=fixed_point_parameters(float(source.abs().max()),bits);delta=torch.tensor(d,dtype=torch.float64)
    codes=torch.round(source/delta).clamp(-(1<<(bits-1)),(1<<(bits-1))-1)
    return codes.to(torch.int8 if bits==8 else torch.int16),delta,(codes*delta).to(tensor.dtype)

def apply_weights(model,policy):
    if policy=='fp32':return []
    bits=16 if policy.endswith('16') else 8;channel=policy.startswith('channel')
    rows=[]
    with torch.no_grad():
        for name,p in iter_weight_parameters(model):
            # Channel policy preserves 1-D normalization affine weights in FP32.
            if channel and p.ndim<2:
                rows.append(dict(tensor=name,policy=policy,values=p.numel(),zeros=int((p==0).sum()),storage_bits=32,delta_count=0));continue
            codes,delta,dq=quantized_weight(p,bits,channel);p.copy_(dq)
            rows.append(dict(tensor=name,policy=policy,values=p.numel(),zeros=int((codes==0).sum()),storage_bits=bits,delta_count=delta.numel()))
    return rows

def training_calibration(root,count,seed):
    batch=root/'cifar-10-batches-py'/'data_batch_1'
    if not batch.exists():batch=root/'data_batch_1'
    with batch.open('rb') as f:p=pickle.load(f,encoding='bytes')
    ids=select_sample_indices(len(p[b'labels']),count,seed)
    data=np.asarray(p[b'data'],dtype=np.uint8).reshape(-1,3,32,32)[ids].astype(np.float32)/255
    data=(data-CIFAR10TestDataset.mean)/CIFAR10TestDataset.std
    return torch.from_numpy(data),dict(file=str(batch.resolve()),sha256=sha256_file(batch),indices=ids,split='training batch 1')

def calibrate(model,images,batch_size):
    maxima={};handles=[]
    def hook(name):
        def collect(module,args,out):
            if torch.is_tensor(out) and out.is_floating_point():
                v=float(out.detach().abs().max());maxima[name]=max(maxima.get(name,0),v)
        return collect
    for name,module in model.named_modules():
        if name and should_hook_module(module):handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.inference_mode():
            for i in range(0,len(images),batch_size):model(images[i:i+batch_size])
    finally:
        for h in handles:h.remove()
    return maxima

def activation_quantization(model,maxima,bits):
    handles=[];clipping={}
    def hook(name,delta):
        def quantize(module,args,out):
            if not torch.is_tensor(out) or not out.is_floating_point():return out
            q=torch.round(out/delta);lower=-(1<<(bits-1));upper=(1<<(bits-1))-1
            stats=clipping.setdefault(name,[0,0]);stats[0]+=int(((q<lower)|(q>upper)).sum());stats[1]+=out.numel()
            return q.clamp(lower,upper)*delta
        return quantize
    for name,module in model.named_modules():
        if name in maxima:handles.append(module.register_forward_hook(hook(name,fixed_point_parameters(maxima[name],bits)[1])))
    return handles,clipping

def run(args):
    torch.set_num_threads(args.threads);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    dataset=CIFAR10TestDataset(args.dataset_root);ids=select_sample_indices(len(dataset),args.samples,0)
    images=torch.stack([dataset[i][0] for i in ids]);labels=np.asarray([dataset[i][1] for i in ids])
    training,train_manifest=training_calibration(args.dataset_root,128,37)
    policies=args.policies.split(',')
    if any(p not in POLICIES for p in policies):raise ValueError('unknown forward policy')
    config=dict(evaluation_ids=ids,evaluation_split='CIFAR-10 test subset' if len(ids)<len(dataset) else 'complete CIFAR-10 test split',n=len(ids),
      dataset_sha256=sha256_file(dataset.batch_file),calibration=train_manifest,policies=policies,
      executable='floating-point operators with quantized/dequantized weights and optional quantized module outputs',
      native_integer_kernel=False,batch_size=args.batch_size,threads=args.threads,seed=0)
    config_file=output/'configuration.json'
    if config_file.exists() and json.loads(config_file.read_text())!=config:
        raise ValueError('Existing accuracy configuration differs; use a new output directory')
    write_json(config_file,config)
    for key in args.models.split(','):
        original,_,path=load_model(key)
        existing=[output/f'{key}_{policy}.json' for policy in policies]
        if all(f.exists() and json.loads(f.read_text()).get('status')=='complete' and
               json.loads(f.read_text()).get('checkpoint_sha256')==sha256_file(path) and
               f.with_name(f.stem+'_predictions.npz').exists() for f in existing):
            print('reuse complete forward policies',key,flush=True);del original;continue
        maxima=calibrate(original,training,args.batch_size)
        write_json(output/f'{key}_calibration.json',maxima)
        for policy in policies:
            summary=output/f'{key}_{policy}.json'
            if summary.exists() and json.loads(summary.read_text()).get('status')=='complete':continue
            model=copy.deepcopy(original);weight_rows=apply_weights(model,policy)
            handles=[];clip={}
            if '_wa' in policy:handles,clip=activation_quantization(model,maxima,16 if policy.endswith('16') else 8)
            predictions=[];started=time.perf_counter()
            try:
                with torch.inference_mode():
                    for i in range(0,len(images),args.batch_size):
                        logits=model(images[i:i+args.batch_size])
                        if not torch.is_tensor(logits):logits=logits.logits
                        if not torch.isfinite(logits).all():raise ValueError('nonfinite logits')
                        predictions.extend(logits.argmax(1).cpu().tolist())
                        if i%128==0:print(key,policy,i,'/',len(ids),flush=True)
            finally:
                for h in handles:h.remove()
            pred=np.asarray(predictions);np.savez_compressed(output/f'{key}_{policy}_predictions.npz',ids=ids,labels=labels,predictions=pred)
            correct=int((pred==labels).sum());baseline=output/f'{key}_fp32_predictions.npz'
            base=np.load(baseline)['predictions'] if baseline.exists() else pred
            write_json(summary,dict(status='complete',model=key,policy=policy,n=len(ids),correct=correct,
                accuracy_percent=100*correct/len(ids),accuracy_drop_pp=100*((base==labels).sum()-correct)/len(ids),
                prediction_agreement_percent=100*float((pred==base).mean()),weights=weight_rows,
                weight_zero_percent=100*sum(r['zeros'] for r in weight_rows)/sum(r['values'] for r in weight_rows) if weight_rows else None,
                checkpoint_sha256=sha256_file(path),elapsed_seconds=time.perf_counter()-started,
                activation_clipped=sum(v[0] for v in clip.values()),activation_values=sum(v[1] for v in clip.values()),
                native_integer_kernel=False))
            del model
        del original

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',default='googlenet,inception_v3,convnextv2_nano')
    p.add_argument('--samples',default='1000');p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--policies',default=','.join(POLICIES))
    p.add_argument('--threads',type=int,default=4);p.add_argument('--dataset-root',type=Path,default=DEFAULT_CIFAR_ROOT)
    p.add_argument('--output',type=Path,default=Path('Results3/validated_20261014/accuracy'));run(p.parse_args())
