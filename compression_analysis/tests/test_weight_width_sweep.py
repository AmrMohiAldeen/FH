"""Numerical equivalence and no-recomputation guarantees for priority 4."""
import hashlib
import math
from pathlib import Path
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from compression_analysis import codecs, validated_codecs as vc
from compression_analysis import weight_width_sweep as sweep
from compression_analysis import width_native
from compression_analysis.phase1_metrics import structural_metrics
from compression_analysis.validated_experiments import measured_structure, quantify
from compression_analysis.validated_analysis import summarize
from compression_analysis.models import MODEL_SPECS
from compression_analysis import validated_experiments as experiments
from compression_analysis import verify_weight_width_sweep as verification
import torch


class ReferenceWriter:
    """Pre-optimization bit-list implementation, retained only as an oracle."""
    def __init__(self):
        self.bits = []
    def write(self, value, width):
        if width < 0 or value < 0 or value >= (1 << width if width else 1):
            raise ValueError('invalid bit value')
        self.bits.extend((value >> bit) & 1 for bit in range(width))
    def write_bytes(self, value):
        for byte in value:
            self.write(byte, 8)
    def extend(self, other):
        self.bits.extend(other.bits)
    def to_bytes(self):
        padding = -len(self.bits) % 8
        bits = self.bits + [0] * padding
        result = bytearray(len(bits)//8)
        for i, bit in enumerate(bits):
            result[i//8] |= bit << (i%8)
        return bytes(result), padding


class WidthSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = sweep.ROOT / '.sweep_test_tmp'
        cls.temp_root.mkdir(exist_ok=True)

    def test_all_registered_models_have_complete_unique_matrix(self):
        args=SimpleNamespace(models='all',widths=[16,32,64,128,256,512],output=Path('unused'),reuse_roots=[])
        with patch.object(sweep,'discover',return_value=[]),patch.object(sweep,'sha256_file',return_value='checkpoint'), \
             patch.object(sweep.width_native,'quantify',side_effect=AssertionError('Planning encoded data')):
            plan=sweep.make_plan(args)
        self.assertEqual(len(plan['items']),216)
        self.assertEqual({i['model'] for i in plan['items']},set(MODEL_SPECS))
        self.assertEqual(len({i['key'] for i in plan['items']}),216)
        self.assertTrue(all(sum(i['model']==m for i in plan['items'])==24 for m in MODEL_SPECS))

    def test_source_cache_quantizes_each_weight_once_and_resumes(self):
        model=torch.nn.Sequential(torch.nn.Conv2d(2,3,1),torch.nn.BatchNorm2d(3),torch.nn.Flatten(),torch.nn.Linear(12,4))
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temp:
            root=Path(temp);checkpoint=root/'checkpoint';checkpoint.write_bytes(b'checkpoint')
            item=dict(model='cct',representation='int8',policy='channel',checkpoint_sha256=hashlib.sha256(b'checkpoint').hexdigest())
            with patch.object(sweep,'load_model',return_value=(model,None,checkpoint)), \
                 patch.object(experiments,'quantized_weight',wraps=experiments.quantized_weight) as quantizer:
                records,manifest=sweep.source_cache(root,item,[])
            self.assertEqual(quantizer.call_count,2)  # Conv and Linear; 1D normalization stays FP32.
            self.assertEqual(len(records),3)
            self.assertTrue(all('delta_bytes' not in r for r in records))
            self.assertEqual(manifest['scale_directory_bytes'],(3+4)*8)
            with patch.object(sweep,'load_model',side_effect=AssertionError('regenerated source')):
                resumed,_=sweep.source_cache(root,item,[])
            self.assertEqual([r['source_bytes'] for r in records],[r['source_bytes'] for r in resumed])

    def test_end_to_end_accounting_and_source_reconstruction(self):
        model=torch.nn.Sequential(torch.nn.Conv2d(2,3,1),torch.nn.BatchNorm2d(3))
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temp:
            root=Path(temp);checkpoint=root/'checkpoint';checkpoint.write_bytes(b'checkpoint')
            item=dict(key='cct_weights_int8_channel_16',model='cct',representation='int8',policy='channel',
                      logical_bytes=16,checkpoint_sha256=hashlib.sha256(b'checkpoint').hexdigest())
            with patch.object(sweep,'load_model',return_value=(model,None,checkpoint)):
                records,manifest=sweep.source_cache(root,item,[])
            for job in sweep.part_jobs(root,item,records):
                sweep.compute_part(job)
            sweep.finish_configuration(root,item,records,manifest)
            plan=dict(items=[item]);sweep.atomic_json(root/'plan.json',plan)
            sweep.export_tables(root,plan)
            with patch.object(verification,'load_model',return_value=(model,None,checkpoint)):
                verification.verify(root)
            result=sweep.read_json(root/'verification.json')
            self.assertEqual(result['status'],'passed')
            self.assertEqual(result['source_reconstructions'],2)
            self.assertGreater(result['independent_stream_decodes'],0)

    def test_codec_bytes_unchanged(self):
        rng = random.Random(1926)
        blocks = []
        for n in (0,1,3,4,7,16,32,64,128,256,512):
            blocks += [bytes(n), bytes([7])*n, rng.randbytes(n)]
            for maximum in (1,7,127,32767):
                blocks.append(b''.join(rng.randint(-maximum,maximum).to_bytes(4,'little',signed=True) for _ in range(n//4)))
        blocks += [b''.join(x.to_bytes(8,'little') for x in (0,0x1234567800000000,0x1234567800000001)*3)]
        for raw in blocks:
            for codec in ('bdi','fpc'):
                actual = vc.encode(codec, raw)
                with patch.object(codecs, '_BitWriter', ReferenceWriter):
                    expected = vc.encode(codec, raw)
                self.assertEqual(actual, expected)
                self.assertEqual(codecs.decode(actual), raw)
                self.assertEqual(vc.decode_canonical(codec,vc.canonical_bytes(actual),len(raw)),raw)

    def test_native_matches_reference_formats_and_metrics(self):
        rng = random.Random(637)
        cases = 0
        for rep in ('fp32','int16','int8'):
            for n in (1,3,4,7,8,16,32,64,128,256,512):
                blocks = [bytes(n),bytes([7])*n,rng.randbytes(n)]
                for maximum in (1,7,127,32767):
                    blocks.append(b''.join(rng.randint(-maximum,maximum).to_bytes(4,'little',signed=True) for _ in range(max(1,n//4))))
                blocks += [b''.join(x.to_bytes(8,'little') for x in (0,0x1234567800000000,0x1234567800000001)*3)]
                for raw in blocks:
                    native = width_native.measure_unique(raw,1,len(raw),rep).iloc[0]
                    expected_metrics = measured_structure(raw,rep)
                    for key,v in expected_metrics.items():
                        if v is None:
                            self.assertTrue(np.isnan(native[key]),key)
                        else:
                            self.assertTrue(np.isclose(native[key],v,rtol=1e-13,atol=1e-13,equal_nan=True),(key,v,native[key]))
                    for codec in ('bdi','fpc'):
                        expected = vc.encode(codec,raw)
                        packed = vc.canonical_bytes(expected)
                        self.assertEqual(native[codec+'_stream'],packed)
                        self.assertEqual(native[codec+'_framed_stream'],expected.encoded)
                        self.assertEqual(native[codec+'_fallback_stream'],vc.fallback_bytes(raw,packed))
                        for field,v in [('payload_bits',expected.payload_bits),('prefix_bits',expected.mode_or_prefix_bits),
                                        ('selector_bits',expected.base_selector_bits),('alignment_bits',expected.alignment_padding_bits),
                                        ('wrapper_bits',expected.serialization_wrapper_bits)]:
                            self.assertEqual(native[codec+'_'+field],v)
                        self.assertEqual(native[codec+'_mode'],expected.selected_mode)
                        if codec=='fpc':
                            for pattern,value in expected.details.items():
                                self.assertEqual(native[pattern],value)
                        self.assertEqual(codecs.decode(expected),raw)
                        self.assertEqual(vc.decode_canonical(codec,native[codec+'_stream'],len(raw)),raw)
                        self.assertEqual(vc.decode_fallback(codec,native[codec+'_fallback_stream'],len(raw)),raw)
                    cases += 1
        self.assertGreater(cases,250)

    def test_native_fuzz_bulk_inverse_map_and_tails(self):
        rng = random.Random(737)
        for width in (16,32,64,128,256,512):
            raw = bytes(width)*8+rng.randbytes(width*9)+bytes([2])*width+bytes([1,2,3])
            actual = width_native.quantify(raw,'int8',width)
            expected = quantify(raw,'int8',width)
            for col in expected.columns:
                if col in width_native.METRICS:
                    np.testing.assert_allclose(actual[col],expected[col],rtol=1e-13,atol=1e-13,equal_nan=True)
                else:
                    self.assertEqual(actual[col].tolist(),expected[col].tolist(),col)

    def test_native_base_delta_modes_and_modular_wrap(self):
        rng = random.Random(7310)
        selected = set()
        for name,bw,dw in codecs.BDI_MODES:
            for length in (16,32,64,128,256,512):
                for negative in (False,True):
                    modulus=1<<(8*bw)
                    base=(modulus-(1<<(8*dw))) if negative else (1<<(8*bw-2))
                    values=[(base+rng.randint(-(1<<(dw*8-2)),1<<(dw*8-2)))%modulus for _ in range(length//bw)]
                    if len(values)>4:
                        values[1]=0;values[3]=modulus-1
                    raw=b''.join(v.to_bytes(bw,'little') for v in values)
                    expected=vc.encode('bdi',raw)
                    selected.add(expected.selected_mode)
                    actual=width_native.measure_unique(raw,1,length,'int8').iloc[0]
                    self.assertEqual(actual.bdi_framed_stream,expected.encoded)
                    self.assertEqual(actual.bdi_stream,vc.canonical_bytes(expected))
                    self.assertEqual(vc.decode_canonical('bdi',actual.bdi_stream,length),raw)
        self.assertTrue({m[0] for m in codecs.BDI_MODES}.issubset(selected),selected)

    def test_structural_metrics_unchanged(self):
        rng = random.Random(377)
        for rep, dtype in [('fp32','<f4'),('int32','<i4'),('int16','<i2'),('int8','i1')]:
            for n in (1,3,16,64,512):
                blocks = [bytes(n), rng.randbytes(n)]
                blocks.append(np.asarray([0,1,-1,100],dtype=dtype).tobytes())
                for raw in blocks:
                    expected = structural_metrics(raw,rep)
                    for k,v in measured_structure(raw,rep).items():
                        if v is None:
                            self.assertIsNone(expected[k])
                        else:
                            self.assertAlmostEqual(v,expected[k],places=12,msg=f'{rep} {n} {k}')

    def test_part_resume_never_calls_codec(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temp:
            raw = bytes(64)+random.Random(2).randbytes(64)+bytes([1,2,3])
            job = dict(path=str(Path(temp)/'p.parquet'),raw=raw,representation='int8',width=64,
                       offset=128,source_id=3,source_sha256=hashlib.sha256(raw).hexdigest(),identity={'test':1})
            first = sweep.compute_part(job)
            self.assertFalse(first['reused'])
            with patch('compression_analysis.weight_width_sweep.width_native.quantify',side_effect=AssertionError('recomputed')):
                second = sweep.compute_part(job)
            self.assertTrue(second['reused'])
            frame = pq.read_table(job['path']).to_pandas()
            self.assertEqual(frame.byte_offset.tolist(),[128,192,256])
            # A crash after the Parquet commit, before its JSON commit, is recoverable.
            Path(job['path']).with_suffix('.json').unlink()
            with patch('compression_analysis.weight_width_sweep.width_native.quantify',side_effect=AssertionError('recomputed')):
                self.assertTrue(sweep.compute_part(job)['reused'])
            with self.assertRaises(ValueError):
                sweep.compute_part({**job,'identity':{'test':2}})

    def test_histograms_equal_direct_summary_with_tails(self):
        rng = random.Random(42)
        frames = [quantify(bytes(128)+rng.randbytes(64)+bytes([3]),'int8',64),
                  quantify(bytes([1])*97,'int8',64)]
        parts = [dict(summaries=sweep.describe(f,64)) for f in frames]
        item = dict(key='test',model='test',representation='int8',policy='dynamic',logical_bytes=64)
        rows = sweep.summary_rows(item,sweep.merge_summaries(parts),16)
        combined = pd.concat(frames,ignore_index=True)
        for r in rows:
            data = combined if r['population']=='all_including_unpadded_tails' else combined[combined.is_tail == (r['population']=='unpadded_tails')]
            suffix = {'packed':'_bytes','framed':'_framed_bytes','fallback':'_fallback_bytes'}[r['accounting']]
            expected = summarize(data.assign(logical_bytes=64),r['codec']+suffix)
            for key in ('n','source_bytes','encoded_bytes','mean','saved_percent','expansion_percent','p50','p90','p95','p99','p100','fit_half'):
                self.assertAlmostEqual(r[key],expected[key],places=12,msg=key)

    def test_corrupt_checkpoint_rejected_without_recompute(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as temp:
            output = Path(temp)
            raw = bytes(65)
            r = dict(source_bytes=raw,source_id=0,source_sha256=hashlib.sha256(raw).hexdigest(),representation='int8')
            item = dict(key='test',model='googlenet',representation='int8',policy='dynamic',logical_bytes=64,checkpoint_sha256='x')
            jobs = list(sweep.part_jobs(output,item,[r]))
            sweep.compute_part(jobs[0])
            self.assertEqual(list(sweep.part_jobs(output,item,[r])),[None])
            with Path(jobs[0]['path']).open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaises(ValueError):
                list(sweep.part_jobs(output,item,[r]))


if __name__=='__main__':
    unittest.main()
