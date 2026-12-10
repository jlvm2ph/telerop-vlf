from __future__ import annotations

from typing import Sequence

import torch
import torch.distributed as dist
from torch import Tensor

from .aggregation import PRIME, FixedPoint, State, masses
from .private_step import RandomDraws
from .rounds import Center, LocalTraining, check_round, commit_round
from .screen import TeleROP
from .storage import RoundState


def gather_vector(local: Tensor, count: int) -> list[Tensor]:
    collected = [torch.empty_like(local) for _ in range(count)]
    dist.all_gather(collected, local.contiguous())
    return collected


def exchange_mean(delta: State, weight: float, scale: int, count: int, shared: bool) -> State:
    result = {}
    field = FixedPoint(scale, count)
    for key, value in delta.items():
        weighted = value.cpu() * weight
        if shared:
            encoded = field.encode(weighted)
            outgoing = torch.stack(list(field.split(encoded))).reshape(-1).contiguous()
            incoming = torch.empty_like(outgoing)
            dist.all_to_all_single(incoming, outgoing)
            subtotal = incoming.reshape(count, -1).sum(0).remainder(PRIME)
            dist.all_reduce(subtotal, op=dist.ReduceOp.SUM)
            result[key] = field.decode(subtotal.remainder(PRIME).view(value.shape), value.dtype)
        else:
            dist.all_reduce(weighted, op=dist.ReduceOp.SUM)
            result[key] = weighted
    return result


def distributed_round(
    model: TeleROP, sites: Sequence[Center], worker: LocalTraining, state: RoundState, draws: RandomDraws
) -> None:
    count = dist.get_world_size()
    rank = dist.get_rank()
    if dist.get_backend() != "gloo" or len(sites) != count:
        raise ValueError("one Gloo process must participate per center")
    check_round(state, sites, worker.spec)
    local = sites[rank]
    result = worker.run(model, state.server.value, local, state, draws)
    summary = torch.tensor([result.quality, result.monitor, result.clipping], dtype=torch.float64)
    releases = gather_vector(summary, count)
    weights = masses([len(site.train) for site in sites], [float(x[0]) for x in releases])
    mean = exchange_mean(
        result.delta, weights[rank], worker.spec.privacy.quantization, count, worker.spec.privacy.shares
    )
    streams = gather_vector(state.generators[local.site].get_state(), count)
    for center, saved in zip(sites, streams):
        state.generators[center.site].set_state(saved)
    commit_round(
        state, sites, [float(x[2]) for x in releases], [float(x[1]) for x in releases], mean, worker.spec
    )
    model.load_state_dict(state.server.value)
