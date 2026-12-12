from typing import Literal, NamedTuple


class PodUnionFlashPolicy(NamedTuple):
    combine_urma: bool
    union_sync: Literal['v5'] | None

    @property
    def backend(self) -> str:
        return (self.union_sync or 'v0') if self.combine_urma else 'mte'


def select_pod_union_flash_policy(num_tokens: int, *, ep: int, local_ranks: int,
                                  hidden: int, intermediate_hidden: int, experts: int,
                                  topk: int, shared: int, low_latency: bool | None,
                                  force_mte: bool = False) -> PodUnionFlashPolicy:
    # The M128/N512 build has one production path for every supported LL batch.
    if force_mte or low_latency is False or num_tokens > 4096 or ep not in (8, 16, 32, 64):
        return PodUnionFlashPolicy(False, None)
    return PodUnionFlashPolicy(True, None)
