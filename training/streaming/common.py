import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

WORK=Path(os.getenv("SHAKEYBOT_WORK",Path.home()/"shakeybot-work"))
DATA=Path(os.getenv("SHAKEYBOT_DATA",Path.home()/"ShakeyBotData"))
DEFAULT_INPUT=DATA/"output/lichess-depth4/archives"
DEFAULT_RUN=WORK/"checkpoints/stream"
MIB=1024**2
FACTORISATION="psqt-v1"


def check(ok,message):
    if not ok:
        raise ValueError(message)


def uses_factorisation(cfg):
    # v1 must remain readable with its original run digest. Older trainers
    # reject v2 before attempting to restore its extra optimiser state.
    version = cfg["version"]
    if version in (1, 2):
        check("activation" not in cfg, "Legacy runs must use implicit CReLU")
    if version == 1:
        check("factorisation" not in cfg, "Unexpected factorisation in a v1 run")
        return False
    check((version == 2 or (version == 3 and cfg.get("activation") == "screlu"))
          and cfg.get("factorisation") == FACTORISATION,
          "Unknown run version, activation or factorisation")
    return True


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


@contextmanager
def exclusive(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a+") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Training run already open") from exc
        yield


@contextmanager
def atomic(path):
    tmp=path.with_name(path.name+".part")
    with tmp.open("wb") as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path,value):
    with atomic(path) as f:
        f.write(json.dumps(value,sort_keys=True,allow_nan=False).encode())
