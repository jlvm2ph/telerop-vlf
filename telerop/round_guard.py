from __future__ import annotations

import fcntl
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator, Sequence

import torch
import torch.distributed as dist

from .rounds import Center, check_round
from .settings import Protocol
from .storage import RoundState, load_tensors, save_atomic


def writer(distributed: bool) -> bool:
    return not distributed or dist.get_rank() == 0


def synchronize(distributed: bool) -> None:
    if distributed:
        dist.barrier()


@contextmanager
def exclusive_run(output: Path, distributed: bool) -> Iterator[None]:
    stream: IO[bytes] | None = None
    acquired = torch.tensor([1], dtype=torch.int32)
    try:
        if writer(distributed):
            output.parent.mkdir(parents=True, exist_ok=True)
            stream = output.with_name(output.name + ".lock").open("ab")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                acquired.zero_()
        if distributed:
            dist.broadcast(acquired, 0)
        if not acquired.item():
            raise ValueError("another training run owns the destination")
        yield
    finally:
        if stream is not None:
            stream.close()


def reservation_path(output: Path) -> Path:
    return output.with_name(output.name + ".pending")


def reserve(
    output: Path,
    signature: str,
    state: RoundState,
    sites: Sequence[Center],
    config: Protocol,
    distributed: bool,
) -> None:
    check_round(state, sites, config)
    marker = reservation_path(output)
    if writer(distributed):
        if marker.exists():
            raise ValueError("an interrupted round must be reconciled before another release")
        save_atomic(
            marker,
            {"signature": signature, "round": state.round + 1, "sites": sorted(c.site for c in sites)},
        )
    synchronize(distributed)


def finish_reservation(output: Path, distributed: bool) -> None:
    if writer(distributed):
        reservation_path(output).unlink(missing_ok=True)
    synchronize(distributed)


def reconcile(
    output: Path,
    signature: str,
    state: RoundState,
    sites: Sequence[Center],
    config: Protocol,
    distributed: bool,
) -> None:
    marker = reservation_path(output)
    record = load_tensors(marker) if marker.exists() else None
    synchronize(distributed)
    if record is None:
        return
    if record["signature"] != signature or record["sites"] != sorted(c.site for c in sites):
        raise ValueError("interrupted release does not belong to this experiment")
    reserved = record["round"]
    if reserved == state.round + 1:
        check_round(state, sites, config)
        for center in sites:
            for event in center.noise.events(center.plan):
                state.ledgers[center.site].record(event)
        state.discarded.append(reserved)
        state.round = reserved
        if writer(distributed):
            state.persist(output, signature, config.learning.seed)
    elif reserved != state.round:
        raise ValueError("interrupted release is inconsistent with the saved round counter")
    finish_reservation(output, distributed)
