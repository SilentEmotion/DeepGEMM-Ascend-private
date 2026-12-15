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
                                  force_mte: bool = False,
                                  force_v5: bool = False) -> PodUnionFlashPolicy:
    if force_mte and force_v5:
        raise ValueError('force_mte and force_v5 cannot both be enabled')
    if force_v5:
        if low_latency is not True or num_tokens > 4096 or ep not in (32, 64) or local_ranks != 8:
            raise ValueError(
                'POD Union V5 requires explicit low_latency=True, num_tokens <= 4096, EP32 or EP64, and local_ranks == 8')
        return PodUnionFlashPolicy(True, 'v5')
    # Default policy keeps V0 across all supported LL batches unless V5 is explicitly requested.
    if force_mte or low_latency is False or num_tokens > 4096 or ep not in (8, 16, 32, 64):
        return PodUnionFlashPolicy(False, None)
    return PodUnionFlashPolicy(True, None)
