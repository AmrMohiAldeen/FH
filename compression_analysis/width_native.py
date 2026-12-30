"""Bulk physical byte emission and verification, compatible with the v3 oracle."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd

from . import codecs
from .util import sha256_file

SOURCE = Path(__file__).parent/'c_bridge/validated_widths.cpp'
METRICS = ('exact_zero_percentage','unique_value_count','byte_entropy',
           'repeated_32bit_fraction','delta_mean_abs','fraction_delta_fits_int8')


def build_library():
    if os.name != 'nt':
        raise RuntimeError('This accelerator currently targets the Windows experiment workstation')
    folder = SOURCE.parent.parent/'build'
    folder.mkdir(exist_ok=True)
    path = folder/f'validated_widths_static_{sha256_file(SOURCE)[:16]}.dll'
    if not path.exists():
        compiler = shutil.which('g++')
        if not compiler:
            raise RuntimeError('g++ is required for the bulk physical codec accelerator')
        command = [compiler,'-O3','-std=c++17','-shared','-static','-static-libgcc','-static-libstdc++',str(SOURCE),'-o',str(path)]
        result = subprocess.run(command,capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(result.stdout+result.stderr)
    return path


@lru_cache(maxsize=1)
def library():
    lib = ctypes.CDLL(str(build_library()))
    ptr = ctypes.c_void_p
    lib.ww_measure.argtypes = [ptr,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr,ptr,ptr]
    lib.ww_measure.restype = ctypes.c_int
    return lib


def measure_unique(raw, count, width, representation):
    source = np.frombuffer(raw,dtype=np.uint8)
    if len(source) != count*width:
        raise ValueError('Native block-array length mismatch')
    meta = np.zeros((count,2,17),dtype=np.int32)
    packed = np.zeros((count,2,width+1),dtype=np.uint8)
    framed = np.zeros((count,2,width+7),dtype=np.uint8)
    fallback = np.zeros((count,2,width+1),dtype=np.uint8)
    metrics = np.empty((count,6),dtype=np.float64)
    code = {'fp32':0,'int8':1,'int16':2,'int32':3}[representation]
    result = library().ww_measure(source.ctypes.data,count,width,code,meta.ctypes.data,
                                 packed.ctypes.data,framed.ctypes.data,fallback.ctypes.data,metrics.ctypes.data)
    if result:
        raise ValueError(f'Native physical encoder/decoder validation failed: {result}')
    data = {name:metrics[:,i] for i,name in enumerate(METRICS)}
    matrix = source.reshape(count,width)
    data.update(all_zero=~np.any(matrix,axis=1),constant_byte=np.all(matrix==matrix[:,:1],axis=1),round_trip_verified=np.ones(count,dtype=bool))
    for c,codec in enumerate(('bdi','fpc')):
        for index,suffix in [(1,'bytes'),(2,'framed_bytes'),(3,'fallback_bytes'),(4,'payload_bits'),(5,'prefix_bits'),
                             (6,'selector_bits'),(7,'alignment_bits'),(8,'wrapper_bits')]:
            data[codec+'_'+suffix] = meta[:,c,index].astype(np.int64)
        if codec=='bdi':
            data[codec+'_mode'] = [codecs.BDI_ID_MODES[int(m)] for m in meta[:,c,0]]
        else:
            data[codec+'_mode'] = np.where(meta[:,c,0]==0,'raw','fpc')
            data.update({f'pattern_{p:03b}_count':meta[:,c,9+p].astype(np.int64) for p in range(8)})
        for array,suffix,length_index in [(packed,'stream',1),(framed,'framed_stream',2),(fallback,'fallback_stream',3)]:
            data[codec+'_'+suffix] = [array[i,c,:meta[i,c,length_index]].tobytes() for i in range(count)]
    return pd.DataFrame(data)


def quantify(raw,rep,width):
    """Keep every observation; only byte-identical computation is shared."""
    full,tail = divmod(len(raw),width)
    chunks = np.frombuffer(raw[:full*width],dtype=f'V{width}')
    unique,inverse = np.unique(chunks,return_inverse=True)
    frames = []
    if full:
        if not np.array_equal(unique[inverse],chunks):
            raise ValueError('Native inverse-map byte verification failed')
        frames.append(measure_unique(unique.tobytes(),len(unique),width,rep))
    if tail:
        frames.append(measure_unique(raw[full*width:],1,tail,rep))
        inverse = np.concatenate([inverse,[len(unique)]])
    if not frames:
        raise ValueError('Empty source chunk')
    stats = pd.concat(frames,ignore_index=True)
    frame = stats.iloc[inverse].reset_index(drop=True)
    frame['block_index'] = np.arange(len(inverse))
    frame['byte_offset'] = frame.block_index*width
    frame['valid_bytes'] = width
    if tail:
        frame.loc[len(frame)-1,'valid_bytes'] = tail
    frame['padding_bytes'] = 0
    frame['is_tail'] = frame.valid_bytes != width
    for codec in ('bdi','fpc'):
        frame['padded_'+codec+'_bytes'] = frame[codec+'_bytes']
    if tail:
        padded = measure_unique(raw[full*width:]+bytes(width-tail),1,width,rep).iloc[0]
        for codec in ('bdi','fpc'):
            frame.loc[len(frame)-1,'padded_'+codec+'_bytes'] = padded[codec+'_bytes']
    return frame
