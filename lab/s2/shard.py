"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    # Bug 2 (skew): keying on the depot sends every HCM parcel (~45 % of the data) to one
    # worker. The full id is unique per parcel, so parcels spread evenly across workers.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Bug 1 (lost/duplicated parcels): built-in hash() of a str is salted per process
    # (PYTHONHASHSEED), so each spawned worker computed a different owner for the same key.
    # A content hash gives the same answer in every process, on every machine, every run.
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n
