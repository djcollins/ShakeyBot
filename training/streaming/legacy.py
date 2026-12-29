"""Recovery for corrected archives sealed before row masks were introduced."""
from pathlib import Path
import subprocess as sp
import tempfile
import zlib
from .common import WORK, check


def rebuild(volume):
    if hasattr(volume,"_fallback"):
        return zlib.decompress(volume._fallback)
    check((WORK/"build/halfkp/scan").is_file(),
          "This legacy archive has no occurrence mask. Supply the optional conflict scanner "
          "or use a sealed archive containing skip_after_four_v1.bin.")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        mask=Path(tmp)/"mask"
        partitions=1
        while partitions<=64:
            combined=0
            for k in range(partitions):
                cmd=[WORK/"build/halfkp/scan",str(k),str(partitions),mask,str(volume.rows)]
                with tempfile.TemporaryFile(dir=tmp) as output, sp.Popen(
                        cmd,stdin=sp.PIPE,stdout=output) as proc:
                    try:
                        with proc.stdin:
                            for _ in range(2):
                                proc.stdin.write(b"board,cp\n")
                                for _,_,_,data in volume.blocks():
                                    proc.stdin.write(data)
                    except BrokenPipeError:
                        pass
                    rc=proc.wait()
                    if rc==42:
                        break
                    check(rc==0 and output.tell()==0,"Legacy volume has unresolved conflicts or scan failed")
                    combined|=int.from_bytes(mask.read_bytes(),"little")
            else:
                bits=combined.to_bytes((volume.rows+7)//8,"little")
                volume._fallback=zlib.compress(bits,1)
                return bits
            partitions*=2
    raise MemoryError("Insufficient RAM for duplicate detection")
