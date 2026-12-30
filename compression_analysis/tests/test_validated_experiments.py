import random,unittest
import torch
from compression_analysis import codecs as old
from compression_analysis import validated_codecs as v
from compression_analysis.accuracy_validation import quantized_weight
from compression_analysis.validated_analysis import quantile,runs,score,summarize
from compression_analysis.validated_experiments import quantify
import numpy as np,pandas as pd

class PhysicalTests(unittest.TestCase):
    def test_actual_packed_and_fallback_streams(self):
        rng=random.Random(704)
        for n in (1,3,4,7,16,32,64,128,256,512):
            for raw in (bytes(n),bytes([7])*n,rng.randbytes(n)):
                for codec in ('bdi','fpc'):
                    e=v.encode(codec,raw);e.validate_accounting();packed=v.canonical_bytes(e)
                    self.assertEqual(old.decode(e),raw)
                    self.assertEqual(v.decode_canonical(codec,packed,n),raw)
                    self.assertEqual(len(packed)*8,e.payload_bits+e.metadata_bits)
                    fallback=v.fallback_bytes(raw,packed)
                    self.assertEqual(v.decode_fallback(codec,fallback,n),raw)
                    self.assertEqual(len(fallback),1+min(n,len(packed)))
    def test_first_non_immediate_base(self):
        raw=b''.join(x.to_bytes(8,'little') for x in [0,0x1234567800000000,0x1234567800000001]*3)
        old_result=old.encode_bdi(raw);new=v.encode_bdi(raw)
        self.assertLess(new.canonical_codec_bytes,old_result.canonical_codec_bytes)
        self.assertEqual(old.decode(new),raw)
    def test_expansion_is_recorded(self):
        raw=random.Random(13).randbytes(64)
        for codec in ('bdi','fpc'):
            e=v.encode(codec,raw)
            self.assertEqual(e.total_encoded_bytes,71)
            self.assertEqual(len(v.canonical_bytes(e)),65)
    def test_quantization_simulation(self):
        x=torch.tensor([[.01,.02],[100.,-50.]])
        q,d,dq=quantized_weight(x,8,True)
        self.assertTrue(torch.allclose(dq,q.double().mul(d).float()))
        self.assertLess(d[0].item(),d[1].item())
        self.assertTrue(torch.all(q[0]!=0))
        global_q,_,_=quantized_weight(x,8,False)
        self.assertTrue(torch.all(global_q[0]==0))

    def test_nearest_rank_not_interpolation(self):
        x=[1,2,65,65]
        self.assertEqual(quantile(x,25),1)
        self.assertEqual(quantile(x,50),2)
        self.assertEqual(quantile(x,99),65)
        self.assertEqual(quantile(x,100),65)
        self.assertTrue(np.isnan(quantile([],99)))

    def test_run_boundaries_and_singletons(self):
        self.assertEqual(runs([True,True,False,True]),[(True,2,0),(False,1,2),(True,1,3)])
        self.assertEqual(runs([]),[])
        self.assertEqual(runs([False]),[(False,1,0)])

    def test_sources_tails_and_duplicate_map(self):
        raw=bytes(64)+bytes(64)+bytes([1,2,3])
        frame=quantify(raw,'int8',64)
        self.assertEqual(frame.valid_bytes.tolist(),[64,64,3])
        self.assertEqual(frame.byte_offset.tolist(),[0,64,128])
        self.assertEqual(frame.is_tail.tolist(),[False,False,True])
        self.assertEqual(frame.bdi_bytes.iloc[0],frame.bdi_bytes.iloc[1])
        self.assertEqual(frame.valid_bytes.sum(),len(raw))
        self.assertTrue(frame.round_trip_verified.all())

    def test_weighted_summary_and_prediction(self):
        df=pd.DataFrame(dict(valid_bytes=[64,64,64,64],logical_bytes=[64]*4,x=[1,32,65,65]))
        q=summarize(df,'x')
        self.assertEqual(q['n'],4);self.assertEqual(q['encoded_bytes'],163)
        self.assertEqual(q['fit_half'],50);self.assertEqual(q['expansion_percent'],50)
        self.assertAlmostEqual(q['saved_percent'],100*(1-163/256))
        self.assertEqual(score([0,1],[0,1])['brier'],0)

if __name__=='__main__':unittest.main()
