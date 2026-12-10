"""Lossless transport of a fine-tuned safetensors file against the local base."""

import argparse
import json
import mmap
import struct
import zlib
from pathlib import Path

import numpy as np


BLOCK = 1 << 20
SIZE = struct.Struct("<Q")


def layout(raw):
    start = 8 + SIZE.unpack_from(raw)[0]
    header = json.loads(raw[8:start])
    return start, [(key, spec) for key,spec in sorted(
        ((key,spec) for key,spec in header.items() if key!="__metadata__"),
        key=lambda item:item[1]["data_offsets"][0])]


def pack_words(data, reference):
    new = np.frombuffer(data,dtype="<u4")
    old = np.frombuffer(reference,dtype="<u4")
    delta = new-old
    signed = delta.view(np.int32)
    code = (delta << 1) ^ (signed >> 31).astype(np.uint32)
    return code.view(np.uint8).reshape(-1,4).T.copy().tobytes()


def unpack_words(data, reference):
    code = np.frombuffer(data,dtype=np.uint8).reshape(4,-1).T.copy().reshape(-1).view("<u4")
    delta = (code >> 1) ^ (np.uint32(0)-(code & np.uint32(1)))
    old = np.frombuffer(reference,dtype="<u4")
    return (old+delta).tobytes()


def encode(base, target, delta):
    with base.open("rb") as b, target.open("rb") as t, delta.open("xb") as output:
        with mmap.mmap(b.fileno(),0,access=mmap.ACCESS_READ) as source, mmap.mmap(t.fileno(),0,access=mmap.ACCESS_READ) as raw:
            start, items = layout(raw)
            base_start, lookup = layout(source)
            lookup=dict(lookup)
            output.write(raw[:start])
            for name,spec in items:
                a,z=spec["data_offsets"]
                prior=lookup.get(name)
                matches = prior and (prior["shape"],prior["dtype"])==(spec["shape"],spec["dtype"]) and (z-a)%4==0
                output.write(bytes([bool(matches)]))
                for p in range(a,z,BLOCK):
                    n=min(BLOCK,z-p)
                    data=raw[start+p:start+p+n]
                    if matches:
                        offset=base_start+prior["data_offsets"][0]+p-a
                        data=pack_words(data,source[offset:offset+n])
                    coded=zlib.compress(data,6)
                    output.write(SIZE.pack(len(coded)))
                    output.write(coded)


def decode(base, delta, target):
    with base.open("rb") as b, delta.open("rb") as stream, target.open("xb") as output:
        with mmap.mmap(b.fileno(),0,access=mmap.ACCESS_READ) as source:
            base_start, lookup=layout(source)
            lookup=dict(lookup)
            head_size=stream.read(8)
            head=head_size+stream.read(SIZE.unpack(head_size)[0])
            _,items=layout(head)
            output.write(head)
            for name,spec in items:
                a,z=spec["data_offsets"]
                matches=stream.read(1)==b"\x01"
                for p in range(a,z,BLOCK):
                    n=min(BLOCK,z-p)
                    compressed=stream.read(SIZE.unpack(stream.read(8))[0])
                    data=zlib.decompress(compressed)
                    if len(data)!=n:
                        raise ValueError("Incomplete delta block")
                    if matches:
                        offset=base_start+lookup[name]["data_offsets"][0]+p-a
                        data=unpack_words(data,source[offset:offset+n])
                    output.write(data)
            if stream.read(1):
                raise ValueError("Delta contains extra data")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("encode","decode"))
    p.add_argument("base",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    (encode if args.mode=="encode" else decode)(args.base,args.source,args.target)
