"""Exercise the EP64 batch sweep on CPU with the native launches stubbed."""

import ast
from contextlib import redirect_stdout
import importlib.util
import os
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'pod_union_policy', TEST_DIR.parent / 'deep_gemm/mega/pod_union_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class FlashCombinePolicyTests(unittest.TestCase):
    def _run_stubbed_matrix(self, combine_policy: str, routing: str = 'uniform'):
        source = (TEST_DIR / 'test_mega_moe.py').read_text(encoding='utf-8')
        main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'test')
        roots, observed, prepared = [], [], []
        group = object()

        class Buffer:
            def __init__(self, group, experts, capacity, topk, hidden, intermediate,
                         num_shared_experts, base=None, *, union_sync=None, union_port_ids=None):
                self.sync = base.sync if base else union_sync
                self.capacity = capacity
                if base is None:
                    roots.append((self.sync, capacity))
                    self.port_ids = union_port_ids
                else:
                    assert base.capacity >= capacity

            def prepare_combine_urma(self, hosts):
                prepared.append((self.sync, tuple(hosts)))
                if self.sync:
                    assert self.port_ids == hosts

            def destroy(self):
                pass

        class Case:
            def __init__(self, group, hidden, intermediate, experts, topk, capacity, shared, *, base, **kwargs):
                self.buffer = Buffer(group, experts, capacity, topk, hidden, intermediate, shared, base)
                self.combine_urma = False

            def create_inputs(self, tokens):
                self.tokens = tokens

            def run_fused(self, **kwargs):
                pass

            def destroy(self):
                self.buffer.destroy()

        native = SimpleNamespace(
            get_symm_buffer_size_for_mega_moe=lambda _ep, _experts, capacity, *args: (capacity, None),
            set_dry_run=lambda _: None)
        scope = dict(
            select_pod_union_flash_policy=policy.select_pod_union_flash_policy,
            init_dist=lambda *_: (0, 64, group),
            deep_gemm=SimpleNamespace(_C=native, SymmBuffer=Buffer),
            dist=SimpleNamespace(barrier=lambda _: None, destroy_process_group=lambda: None),
            torch=SimpleNamespace(npu=SimpleNamespace(empty_cache=lambda: None)),
            groupby=groupby, MegaMoECase=Case, dist_print=lambda *args, **kwargs: None,
            benchmark=lambda case, *args, **kwargs: observed.append(
                (case.tokens, case.buffer.sync, case.combine_urma)))
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'test_mega_moe.py', 'exec'), scope)
        args = SimpleNamespace(
            num_processes=8, low_latency=True, combine_policy=combine_policy, profile_timer=False, timer_dir=None,
            clock_align=False, skip_baseline=True, routing=routing, rms_norm=False, rms_eps=None,
            out_dtype='bf16', skip_correctness=True, skip_prof=False, samples_dir=None,
            skip_baseline_timing=True, measure_timer=False,
            configs=[((5120, 2304), 384, 6, bs, 1, None, 10.0) for bs in (32, 64, 128, 256, 512, 1024)])
        scope['torch'].bf16 = object()
        with patch.dict(os.environ):
            os.environ.pop('DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS', None)
            with redirect_stdout(StringIO()):
                scope['test'](0, args)
        return roots, prepared, observed

    def test_matrix_allocates_and_prepares_each_workspace_once(self):
        roots, prepared, observed = self._run_stubbed_matrix('auto')
        self.assertEqual(roots, [(None, 1024)])
        hosts = tuple(rank // 8 for rank in range(64))
        self.assertEqual(prepared, [(None, hosts)])
        self.assertEqual(observed, [(32, None, True), (64, None, True), (128, None, True),
                                    (256, None, True), (512, None, True), (1024, None, True)])

    def test_old_threshold_override_does_not_change_v0(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=True)
        select = policy.select_pod_union_flash_policy
        with patch.dict(os.environ, {'DEEP_GEMM_POD_UNION_URMA_MIN_TOKENS': '256'}):
            self.assertEqual([select(bs, **flash).backend for bs in (1, 8, 16, 32, 64, 128, 256, 512, 1024)],
                             ['v0'] * 9)
            self.assertEqual(select(32, **flash, force_mte=True).backend, 'mte')
            self.assertEqual(select(32, **(flash | {'ep': 32})).backend, 'v0')

    def test_default_covers_supported_shapes_and_batches(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=None)
        select = policy.select_pod_union_flash_policy
        self.assertEqual(select(1024, **flash).backend, 'v0')
        self.assertEqual(select(1024, **flash, force_mte=True).backend, 'mte')
        for changes in ({'ep': 8}, {'ep': 16}, {'ep': 32}, {'local_ranks': 4}, {'hidden': 7168}, {'shared': 0}):
            with self.subTest(changes=changes):
                self.assertEqual(select(1024, **(flash | changes)).backend, 'v0')
        self.assertEqual(select(1024, **(flash | {'low_latency': False})).backend, 'mte')
        self.assertEqual(select(1024, **(flash | {'ep': 4})).backend, 'mte')
        self.assertEqual(select(4097, **flash).backend, 'mte')
        for bs in (0, 192, 768, 4096):
            with self.subTest(bs=bs):
                self.assertEqual(select(bs, **flash).backend, 'v0')

    def test_force_v5_policy_and_matrix_allocation(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=True)
        select = policy.select_pod_union_flash_policy
        for bs in (32, 64, 128, 256, 512, 1024, 2048):
            selected = select(bs, **flash, force_v5=True)
            self.assertEqual(selected, policy.PodUnionFlashPolicy(True, 'v5'))
            self.assertEqual(selected.backend, 'v5')
        self.assertEqual(select(256, **(flash | {'ep': 32}), force_v5=True).backend, 'v5')
        for bad in ({'ep': 16}, {'local_ranks': 4}, {'low_latency': False}, {'low_latency': None}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    select(256, **(flash | bad), force_v5=True)
        with self.assertRaises(ValueError):
            select(4097, **flash, force_v5=True)
        with self.assertRaises(ValueError):
            select(256, **flash, force_mte=True, force_v5=True)

        roots, prepared, observed = self._run_stubbed_matrix('v5', routing='balanced')
        self.assertEqual(roots, [('v5', 1024)])
        hosts = tuple(rank // 8 for rank in range(64))
        self.assertEqual(prepared, [('v5', hosts)])
        self.assertEqual(observed, [(32, 'v5', True), (64, 'v5', True), (128, 'v5', True),
                                    (256, 'v5', True), (512, 'v5', True), (1024, 'v5', True)])


if __name__ == '__main__':
    unittest.main()
