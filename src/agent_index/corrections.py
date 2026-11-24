"""IPI v2 timing corrections applied to pinned AISim SOL timings.

AISim 0.13 SOL prices several decode kernels above a one-pass roofline and has
no SOL path for wide-EP all-to-all. Each correction replaces one native leaf
or merged attention operation; every other timing stays native. The physical
argument and review status of each is in docs/V2_CHANGES.md.
"""
import copy
import json
import math
from pathlib import Path

import yaml

from .interconnect import NativeLeaves
from .simulation import CONTEXT, NEXTN

ATTENTION_MATH_MODES = ('bf16', 'fp8')
VERIFY_TOKENS = NEXTN + 1
DENSE_DECODE_ATTENTION = ('GenerationAttention', 'GenerationMla')
DENSE_PREFILL_ATTENTION = {'ContextAttention', 'ContextMla'}
# Verify reads the cache once for all verify tokens; the draft reads its cache
# once for all drafted tokens.
CACHE_READ_PASSES = {'generation_attention': VERIFY_TOKENS, 'draft_attention': NEXTN}
# FP8 payload plus four scale bytes per 128 elements, relative to BF16.
FP8_DISPATCH_BYTES_PER_BF16 = (1 + 4 / 128) / 2
# Bytes AISim charges per cached indexer key, per query token.
DSA_INDEXER_KEY_BYTES = 132
# One state read and one write, against one read and one write per verify token.
KDA_VERIFY_STATE_FRACTION = 2 / (1 + VERIFY_TOKENS)
# Probe context for the batch-independent DCP projection overhead.
DCP_PROBE_TOKENS = 2049


def read_gpu_profile(config):
    path = Path(config['systems_paths'][0]) / (config['system'] + '.yaml')
    return yaml.safe_load(path.read_text())['gpu']


def get_fp8_per_bf16_compute(gpu):
    return gpu['fp8_tc_flops'] / gpu['bfloat16_tc_flops']


def get_all_to_all_fraction(dispatch):
    """Bytes of a deduplicated all-to-all relative to the all-gather AISim prices."""
    ranks = dispatch['attention_dp_size']
    expert_ranks = dispatch['moe_ep_size']
    hit = 1 - (1 - 1 / expert_ranks) ** dispatch['topk']
    payload = FP8_DISPATCH_BYTES_PER_BF16 if dispatch['pre_dispatch'] else 1.
    return min(1., ranks / (ranks - 1) * hit * payload)


def get_dense_attention_ms(roofline, name, bf16_slowdown):
    """One cache read per step; arithmetic optionally repriced from FP8 to BF16."""
    math_ms = roofline['math_ms']
    memory_ms = roofline['memory_ms'] / CACHE_READ_PASSES[name]
    return max(math_ms * bf16_slowdown, memory_ms)


def get_prefill_ms(operations, graph, gpu, attention_math):
    """Prefill step time; FP8 attention arithmetic is the v2 sensitivity case."""
    kinds = {next(iter(json.loads(op._spec_json()))) for op in graph.context_ops
             if op._name == 'context_attention'}
    dense = kinds <= DENSE_PREFILL_ATTENTION
    total = 0.
    for operation in operations:
        ms = operation['latency_ms']
        roofline = operation['details'].get('sol') or {}
        if (attention_math == 'fp8' and dense and operation['name'] == 'context_attention'
                and roofline.get('math_ms') is not None):
            ms = max(roofline['math_ms'] / get_fp8_per_bf16_compute(gpu), roofline.get('memory_ms') or 0.)
        total += ms
    return total


class DecodeCorrections:
    """Corrected decode step time for one model graph and layout."""

    def __init__(self, config, graph, attention_math):
        if attention_math not in ATTENTION_MATH_MODES:
            raise ValueError('Unknown attention arithmetic: ' + attention_math)
        self.leaves = NativeLeaves(config, graph, 'decode', False)
        self.gpu = read_gpu_profile(config)
        self.bf16_slowdown = get_fp8_per_bf16_compute(self.gpu) if attention_math == 'bf16' else 1.
        self.probes = {}
        tree = self.leaves.tree
        self.named = [(kind, dict(value, name=value['name'].split('_', 2)[2]))
                      for leaf in tree.leaves for kind, value in leaf.items()]
        self.top_level = {node[1] for node in tree.tree[1] if node[0] == 'leaf'}
        fractions = {value['full_frac'] for kind, value in self.named if kind == 'DsaGeneration'}
        if len(fractions) > 1:
            raise ValueError('Unaudited mixed indexer-sharing fractions')
        self.fresh_topk_fraction = fractions.pop() if fractions else 1.

    def _probe(self, key, kind, value, tokens):
        """Native time of one rewritten leaf at a single request."""
        if key not in self.probes:
            rows = self.leaves.handle.evaluate_ops_json(json.dumps([{kind: value}]),
                is_context=False, batch_size=VERIFY_TOKENS, s=tokens, prefix=0)
            self.probes[key] = rows[0][1]
        return self.probes[key]

    def _dispatch_ms(self, kind, value, native_ms):
        local = dict(copy.deepcopy(value), attention_dp_size=1, name='local_' + value['name'])
        local_ms = self._probe(('local', value['name']), kind, local, CONTEXT + 1)
        return local_ms + max(0., native_ms - local_ms) * get_all_to_all_fraction(value)

    def _sparse_attention_ms(self, kind, value, native_ms, batch):
        dcp = value.get('dcp_size', 1)
        reread_bytes = ((VERIFY_TOKENS - 1) * batch * value['scale_factor'] * value['full_frac']
                        * math.ceil((CONTEXT + 1) / dcp) * DSA_INDEXER_KEY_BYTES)
        ms = native_ms - reread_bytes / self.gpu['mem_bw'] * 1000
        if dcp > 1:
            striped = dict(copy.deepcopy(value), name='striped')
            whole = dict(copy.deepcopy(value), name='whole', dcp_size=1)
            ms -= max(0., self._probe(('striped', value['name']), kind, striped, DCP_PROBE_TOKENS)
                      - self._probe(('whole', value['name']), kind, whole, DCP_PROBE_TOKENS))
        return max(ms, 0.)

    def _leaf_ms(self, kind, value, native_ms, batch):
        name = value['name']
        if kind == 'MoeDispatch' and value['attention_dp_size'] > 1:
            return self._dispatch_ms(kind, value, native_ms)
        if kind == 'DsaGeneration':
            return self._sparse_attention_ms(kind, value, native_ms, batch)
        if name == 'generation_kda_verify':
            return native_ms * KDA_VERIFY_STATE_FRACTION
        if 'dcp_topk' in name:
            return native_ms * self.fresh_topk_fraction
        return native_ms

    def step_ms(self, operations, batch):
        rooflines = {o['name']: o['details'].get('sol') or {} for o in operations}
        corrected = [self._leaf_ms(kind, value, ms, batch)
                     for (kind, value), ms in zip(self.named, self.leaves.times(batch))]
        # AISim reports same-named attention leaves as one merged roofline, so
        # the corrected time is charged once and the other leaves are zeroed.
        charged = set()
        for i, (kind, value) in enumerate(self.named):
            name = value['name']
            if name not in CACHE_READ_PASSES or kind not in DENSE_DECODE_ATTENTION or not rooflines[name]:
                continue
            if i not in self.top_level:
                raise ValueError('Unaudited attention inside an overlap group: ' + name)
            corrected[i] = 0. if name in charged else get_dense_attention_ms(
                rooflines[name], name, self.bf16_slowdown)
            charged.add(name)
        return self.leaves.tree.fold(corrected)
