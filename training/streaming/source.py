"""Read verified 7-Zip groups into bounded RAM. The producer's row cap is applied before augmentation."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import ctypes as ct
import hashlib
import json
import shutil
import subprocess as sp
import zlib

import numpy as np
from .common import WORK, MIB, check, sha
from training.dataset_audit import corrected_files

SEVEN=shutil.which("7zz") or shutil.which("7za") or str(WORK/"tools/7zip/usr/lib/7zip/7za")
LIB=WORK/"build/halfkp/stream.so"
BLOCK_LIMIT=512*MIB
DTYPE=np.dtype([("i","<u2",(2,30)),("m","u1",(2,30)),("s","i1"),("reserved","u1",3),("y","<f4")])
assert DTYPE.itemsize==188
COUNTERS="source skipped train validation clipped white mates stalemates checks horizontal negative zero positive".split()


def ordered(tasks,fn,threads,capacity):
    """Bound submissions including completed results waiting for earlier work."""
    work=deque()
    pool=ThreadPoolExecutor(max_workers=threads)
    try:
        for t in tasks:
            work.append(pool.submit(fn,t))
            if len(work)>=capacity:
                yield work.popleft().result()
        while work:
            yield work.popleft().result()
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        if hasattr(tasks,"close"):
            tasks.close()


class Volume:
    def __init__(self,entry):
        self.path=Path(entry["path"])
        self.sha=entry["sha256"]
        check(sha(self.path)==self.sha,f"Archive checksum mismatch: {self.path}")
        listing=sp.check_output([SEVEN,"l","-slt","-ba",self.path],text=True,start_new_session=True)
        self.members={}
        sizes={}
        for raw in listing.strip().split("\n\n"):
            info=dict(line.split(" = ",1) for line in raw.splitlines() if " = " in line)
            name=info["Path"]
            check(name not in self.members and "/" not in name and "\\" not in name,"Invalid 7z member")
            n=int(info["Size"])
            block=int(info["Block"])
            sizes[block]=sizes.get(block,0)+n
            check(0<n and sizes[block]<=BLOCK_LIMIT,"Solid group exceeds 512 MiB budget")
            self.members[name]=(block,n,info["CRC"])
        check(self.members["provenance.json"][1]<=32*MIB,"Oversized provenance")
        meta=json.loads(self.extract(["provenance.json"]))
        self.meta=meta
        check(corrected_files(meta) is not None and meta["config"]["depth"]==4 and
              meta["config"]["skip"]==8,"Expected corrected depth-4 Lichess archive")
        self.rows=meta["rows"]
        check(0<self.rows<=10**9,"Invalid volume size")
        self.parts={}
        self.groups=[]
        total=0
        previous=None
        for i,part in enumerate(meta["parts"]):
            if not part["rows"]:
                continue
            name=f"positions_{i:06d}.csv"
            ref=part["files"][name]
            block,n,crc=self.members[name]
            check((n,crc)==(ref["size"],ref["crc"]) and 0<part["rows"]<=4_000_000,
                  f"Invalid part: {name}")
            self.parts[name]=(total,part["rows"],ref)
            if previous!=block:
                self.groups.append([])
            previous=block
            self.groups[-1].append(name)
            total+=part["rows"]
        check(total==self.rows and list(self.parts)==[k for k in self.members if k.endswith(".csv")],
              "CSV order or count mismatch")
        self.selection=meta.get("selection")
        if self.selection:
            sel=self.selection
            check(sel["version"]==1 and sel["limit"]==4 and sel["order"]=="source-lsb0"
                  and sel["name"]=="skip_after_four_v1.bin" and
                  self.members[sel["name"]][1]==sel["size"]==(self.rows+7)//8,"Invalid cap metadata")

    def extract(self,names):
        size=sum(self.members[n][1] for n in names)
        check(size<=BLOCK_LIMIT,"Read group too large")
        data=bytearray(size)
        with sp.Popen([SEVEN,"x","-so","-bd","-y",self.path,*names],stdout=sp.PIPE,start_new_session=True) as p:
            try:
                read=p.stdout.readinto(data)
                check(read==size and not p.stdout.read(1) and p.wait()==0,"Incomplete archive group")
            finally:
                if p.poll() is None:
                    p.kill()
        return data

    def group(self,names):
        data=memoryview(self.extract(names))
        out=[]
        for name in names:
            start,rows,ref=self.parts[name]
            view,data=data[:ref["size"]],data[ref["size"]:]
            check(hashlib.sha256(view).hexdigest()==ref["sha256"] and
                  f"{zlib.crc32(view):08X}"==ref["crc"],f"Damaged or reordered CSV: {name}")
            check(view[:9]==b"board,cp\n" and view[-1]==10,"Unexpected CSV layout")
            out.append((name,start,rows,view[9:]))
        return out

    def blocks(self,offset=0):
        groups=(g for g in self.groups if sum(self.parts[g[-1]][:2])>offset)
        with closing(ordered(groups,self.group,2,2)) as batches:
            for members in batches:
                yield from members

    def mask(self):
        if not self.selection:
            from .legacy import rebuild
            return rebuild(self)
        bits=self.extract([self.selection["name"]])
        check(hashlib.sha256(bits).hexdigest()==self.selection["sha256"] and
              int.from_bytes(bits,"little").bit_count()==self.selection["skipped"],
              "Selection mask mismatch")
        return bits

    def chunks(self,offset):
        check(0<=offset<=self.rows,"Invalid source cursor")
        bits=np.frombuffer(self.mask(),dtype=np.uint8)
        with closing(self.blocks(offset)) as blocks:
            for name,start,rows,buf in blocks:
                if start+rows<=offset:
                    continue
                ends=np.flatnonzero(np.frombuffer(buf,dtype=np.uint8)==10)+1
                check(len(ends)==rows,f"Row count mismatch: {name}")
                keepbits=np.unpackbits(bits[start//8:(start+rows+7)//8],bitorder="little")
                skip=keepbits[start%8:start%8+rows]
                for first in range(max(0,offset-start),rows,10000):
                    last=min(first+10000,rows)
                    begin=ends[first-1] if first else 0
                    yield name,first,start+last,bytes(buf[begin:ends[last-1]]),skip[first:last].tobytes()


class Encoder:
    def __init__(self,mode):
        self.mode=mode
        self.fn=ct.CDLL(str(LIB)).stream_halfkp
        self.fn.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_char_p,ct.c_size_t,ct.c_int,
                          ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_char_p,ct.c_size_t]
        self.fn.restype=ct.c_int

    def __call__(self,chunk):
        name,first,end,raw,skip=chunk
        out=np.empty(4*len(skip),dtype=DTYPE)
        counts=np.zeros(len(COUNTERS),dtype="<u8")
        err=ct.create_string_buffer(512)
        n=self.fn(raw,len(raw),skip,len(skip),self.mode,out.ctypes.data,len(out),
                  counts.ctypes.data,err,len(err))
        check(n>=0,f"{name} after {first} data rows: {err.value.decode(errors='replace')}")
        check(n==counts[2 if self.mode==1 else 3] and counts[0]==len(skip),"Native row mismatch")
        # Trim allocations during validation so even mostly empty chunks stay small.
        return end,out[:n] if self.mode==1 else out[:n].copy(),counts


def windows(volume,cfg,mode,offset=0):
    workers=cfg["workers"]
    result=ordered(volume.chunks(offset),Encoder(mode),workers,workers*2)
    pieces=[]
    stats=np.zeros(len(COUNTERS),dtype=np.uint64)
    with closing(result):
        for end,rows,counts in result:
            pieces.append(rows)
            stats+=counts
            if len(pieces)==cfg["window"] or end==volume.rows:
                values=np.concatenate(pieces,casting="no")
                pieces.clear()
                yield end,values,stats
                stats=np.zeros(len(COUNTERS),dtype=np.uint64)
    check(not pieces and not stats.any(),"Incomplete shuffle window")
