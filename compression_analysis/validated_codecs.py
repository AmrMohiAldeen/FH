"""Versioned physical streams; legacy and normalized-v2 codecs stay unchanged.

BDI v3 follows the paper's first non-immediate explicit base (section 5.1).
Canonical streams really pack the mode, selectors/prefixes, payload and alignment.
Their source length is supplied by the tensor/block directory. F1/B1 streams
carry their own source length. Optional fallback has its own emitted flag byte.
"""
from . import codecs as old

IMPLEMENTATION = {'fpc': 'fpc-patterns-v2-packed-v3', 'bdi': 'bdi-first-non-immediate-packed-v3'}


def _candidate(source, name, base_width, delta_width):
    if not source or len(source) % base_width:
        return None
    values = [int.from_bytes(source[i:i+base_width], 'little') for i in range(0,len(source),base_width)]
    bits=base_width*8; mask=(1<<bits)-1
    # This differs deliberately from normalized-v2's unconditional values[0].
    base=next((v for v in values if not old._fits_signed(old._signed(v,bits),delta_width*8)),0)
    selectors=[];deltas=[]
    for v in values:
        immediate=old._signed(v,bits);delta=old._signed((v-base)&mask,bits)
        if old._fits_signed(immediate,delta_width*8): selectors.append(1);deltas.append(immediate)
        elif old._fits_signed(delta,delta_width*8): selectors.append(0);deltas.append(delta)
        else: return None
    body=old._BitWriter();body.write_bytes(base.to_bytes(base_width,'little'))
    for s in selectors:body.write(s,1)
    for d in deltas:body.write(d&((1<<(delta_width*8))-1),delta_width*8)
    data,padding=body.to_bytes()
    return dict(name=name,body=data,payload_bits=bits+len(values)*delta_width*8,
                selector_bits=len(values),explicit_base=base,delta_width=delta_width,
                zero_count=sum(selectors),explicit_count=len(values)-sum(selectors))


def encode_bdi(source):
    source=bytes(source)
    candidates=[dict(name='raw',body=source,payload_bits=len(source)*8,selector_bits=0,
                     explicit_base=None,delta_width=None,zero_count=0,explicit_count=0)]
    if not any(source): candidates.append(dict(name='zero',body=b'',payload_bits=0,selector_bits=0,
                                               explicit_base=0,delta_width=0,zero_count=0,explicit_count=0))
    if source and len(source)%8==0 and source==source[:8]*(len(source)//8):
        candidates.append(dict(name='repeat_8byte',body=source[:8],payload_bits=64,selector_bits=0,
                               explicit_base=int.from_bytes(source[:8],'little'),delta_width=0,
                               zero_count=0,explicit_count=len(source)//8))
    for args in old.BDI_MODES:
        candidate=_candidate(source,*args)
        if candidate:candidates.append(candidate)
    c=min(candidates,key=lambda c:(4+c['payload_bits']+c['selector_bits']+7)//8)
    mode=old.BDI_MODE_IDS[c['name']];data=old.FRAME.pack(b'B1',mode,len(source))+c['body']
    padding=(-(4+c['payload_bits']+c['selector_bits']))%8
    canonical=c['payload_bits']+4+c['selector_bits']+padding
    result=old.EncodedBlock('bdi',data,c['payload_bits'],4,c['selector_bits'],len(data)*8-canonical,
                            padding,c['name'],dict(explicit_base=c['explicit_base'],delta_width=c['delta_width'],
                            zero_base_selector_count=c['zero_count'],explicit_base_selector_count=c['explicit_count']))
    result.validate_accounting()
    return result


def encode(codec,source):
    return encode_bdi(source) if codec=='bdi' else old.encode_fpc(source)


def canonical_bytes(result):
    _,mode,length=old.FRAME.unpack_from(result.encoded)
    mode_bits=4 if result.codec=='bdi' else 1
    body_bits=result.payload_bits+result.base_selector_bits+(result.mode_or_prefix_bits-1 if result.codec=='fpc' else 0)
    body=int.from_bytes(result.encoded[old.FRAME.size:],'little')&((1<<body_bits)-1)
    packed=(mode|(body<<mode_bits)).to_bytes((mode_bits+body_bits+7)//8,'little')
    assert len(packed)==result.canonical_codec_bytes
    return packed


def decode_canonical(codec,data,length):
    mode_bits=4 if codec=='bdi' else 1
    if not data:raise ValueError('missing canonical mode')
    value=int.from_bytes(data,'little');mode=value&((1<<mode_bits)-1)
    packed=(value>>mode_bits).to_bytes((len(data)*8-mode_bits+7)//8,'little')
    if mode==0:packed=packed[:length] # canonical final alignment is not source data
    elif codec=='bdi' and old.BDI_ID_MODES[mode]=='repeat_8byte':packed=packed[:8]
    elif codec=='bdi' and old.BDI_ID_MODES[mode]=='zero':packed=b''
    framed=old.FRAME.pack(b'B1' if codec=='bdi' else b'F1',mode,length)+packed
    return old.decode_bdi(framed) if codec=='bdi' else old.decode_fpc(framed)


def fallback_bytes(source,canonical):
    return b'\x00'+source if len(source)<=len(canonical) else b'\x01'+canonical


def decode_fallback(codec,data,length):
    if not data:raise ValueError('missing fallback flag')
    if data[0]==0:
        if len(data)!=length+1:raise ValueError('bad fallback source length')
        return data[1:]
    if data[0]==1:return decode_canonical(codec,data[1:],length)
    raise ValueError('unknown fallback flag')
