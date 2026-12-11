"""DSA math, request ownership and closed-pool/tail boundaries on CPU."""

import pytest
import torch

from sgl_amd_mono.glm53_flash.gfx936 import dsa_reference as ref
from sgl_amd_mono.glm53_flash.gfx936.contract import ContractError
from sgl_amd_mono.glm53_flash.gfx936.dsa import DSACache


def test_compact_single_request_cache_uses_one_physical_slot():
    cache = DSACache(1, 32, compact_padding=True)
    assert cache.slot_base == 1
    assert cache.kv.shape == (2, 32, 512)
    assert cache.kv.untyped_storage().nbytes() == 32 * 512 * 2
    assert cache.index.untyped_storage().nbytes() == 8 * 128
    cache.kv[1, 2, 3] = 7
    cache.lengths[1] = 3
    copied = cache.clone()
    assert copied.compact_padding and copied.lengths[1] == 3
    assert copied.kv[1, 2, 3] == 7
    with pytest.raises(ContractError, match="one live request"):
        DSACache(2, 32, compact_padding=True)


def test_hadamard_matches_an_independent_sylvester_matrix():
    h = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    x = (torch.arange(3 * 128).reshape(3, 128) % 13 - 6).bfloat16()
    expected = (x.double() @ h.T * (128**-0.5)).bfloat16()
    torch.testing.assert_close(ref.hadamard(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(h @ h.T, torch.eye(128, dtype=torch.float64) * 128)


def test_pool_compression_uses_per_column_token_softmax_and_two_bf16_rounds():
    keys = torch.arange(4 * 128).reshape(4, 128).remainder(23).bfloat16()
    gates = torch.zeros_like(keys)
    ape = torch.zeros(4, 128)
    # Different columns select different token rows; an across-column softmax fails.
    ape[0, :64] = 80
    ape[3, 64:] = 80
    packed, scale = ref.compress_pool(keys, gates, ape)
    expected_pool = torch.cat((keys[0, :64], keys[3, 64:]))
    expected, expected_scale = ref.quantize_index(ref.hadamard(expected_pool))
    assert torch.equal(packed, expected) and torch.equal(scale, expected_scale)
    assert torch.equal(torch.log2(scale), torch.log2(scale).round())


@pytest.mark.parametrize("length", [1, 3, 4, 2047, 2048, 2051])
def test_short_sequences_keep_every_token_in_order(length):
    scores = torch.randn(1, (length + 3) // 4)
    selected = ref.select_tokens(scores, [length - 1])[0]
    assert torch.equal(selected[:length], torch.arange(length, dtype=torch.int32))
    assert (selected[length:] == -1).all()


def test_topk_ties_are_stable_and_partial_tail_is_always_included():
    scores = torch.zeros(2, 1025)
    scores[0, 1000] = 4
    scores[1] = torch.arange(1025).float()
    selected = ref.select_tokens(scores, [4102, 4099])
    pools = selected[0, :2048].reshape(512, 4)[:, 0] // 4
    assert pools.tolist() == [1000, *range(511)]
    assert selected[0, 2048:].tolist() == [4100, 4101, 4102]
    assert selected[1, :4].tolist() == [4096, 4097, 4098, 4099]
    assert (selected[1, 2048:] == -1).all()
    assert selected[0].unique().numel() == 2051


def test_index_head_gate_is_signed_and_applies_query_key_scales():
    cache = DSACache(1, 4)
    cache.index[1, 0] = torch.ones(128).to(torch.float8_e4m3fn).view(torch.uint8)
    cache.scale[1, 0] = 2
    query = torch.ones(1, 32, 128).to(torch.float8_e4m3fn).view(torch.uint8)
    qscale = torch.full((1, 32), 0.5)
    weights = torch.zeros(1, 32)
    weights[0, 0] = -3
    scores = ref.index_scores(query, qscale, weights, [1], [3], cache)
    torch.testing.assert_close(scores, torch.tensor([[-6.0]]))


def test_cache_write_preserves_padding_and_other_request_rows():
    torch.manual_seed(17)
    cache = DSACache(3, 12)
    for tensor in cache.buffers().values():
        tensor.fill_(1)
    before = {name: t.clone() for name, t in cache.buffers().items()}
    raw_kv = torch.randn(2, 512).bfloat16()
    key = torch.randn(2, 128).bfloat16()
    gate = torch.randn(2, 128).bfloat16()
    ref.write_cache(
        raw_kv,
        key,
        gate,
        torch.ones(512),
        torch.ones(128),
        torch.zeros(128),
        torch.zeros(4, 128),
        [3, 0],
        [7, -1],
        cache,
    )
    regions = {
        "kv": (3, 7),
        "index": (3, 1),
        "scale": (3, 1),
        "tail_key": (3, 3),
        "tail_gate": (3, 3),
    }
    for name, tensor in cache.buffers().items():
        untouched = tensor.clone()
        untouched[regions[name]] = before[name][regions[name]]
        assert torch.equal(untouched, before[name]), name


@pytest.mark.parametrize(
    "requests,positions",
    [
        ([1, 1], [0, 0]),
        ([1], [1]),
        ([3], [0]),
        ([0], [0]),
        ([1], [-1]),
        ([1], [4]),
        ([1.0], [0]),
    ],
)
def test_invalid_cache_ownership_is_rejected_before_writes(requests, positions):
    cache = DSACache(2, 4)
    with pytest.raises(ContractError):
        cache.validate(requests, positions)
    assert cache.lengths == [0, 0, 0]
    assert not cache.kv.any()


def test_reset_does_not_make_stale_future_tokens_visible():
    cache = DSACache(2, 8)
    cache.lengths[2] = 7
    cache.kv[2].fill_(20)
    cache.reset(2)
    cache.validate([2, 0], [0, -1])
    selected = ref.select_tokens(torch.zeros(2, 2), [0, -1])
    assert selected[0, 0] == 0 and (selected[0, 1:] == -1).all()
    assert (selected[1] == -1).all()
    cache.poisoned = True
    with pytest.raises(ContractError, match="poisoned"):
        cache.validate([2], [0])
    with pytest.raises(ContractError, match="poisoned"):
        cache.reset(2)


def test_attention_reads_only_selected_past_tokens_of_its_own_request():
    cache = DSACache(2, 8)
    cache.kv[1].fill_(40)
    cache.kv[2, 0].fill_(2)
    cache.kv[2, 2].fill_(6)
    cache.kv[2, 5].fill_(100)
    selected = torch.full((2, 2051), -1, dtype=torch.int32)
    selected[0, :3] = torch.tensor([0, 2, 5])
    output = ref.attend(
        torch.zeros(2, 8, 512).bfloat16(), selected, [2, 0], [2, -1], cache
    )
    torch.testing.assert_close(output[0], torch.full((8, 512), 4, dtype=torch.bfloat16))
    assert not output[1].any()


def test_absorbed_and_value_projections_keep_head_and_kv_b_halves_separate():
    weights = torch.zeros(8, 512, 512, dtype=torch.bfloat16)
    for head in range(8):
        weights[head, :256, :256] = torch.eye(256) * (head + 1)
        weights[head, 256:, 256:] = torch.eye(256) * (head + 2)
    query = torch.ones(2, 8, 256, dtype=torch.bfloat16)
    absorbed = ref.absorb(query, weights.flatten(0, 1))
    expected = torch.arange(1, 9).reshape(1, 8, 1).expand(2, 8, 256).bfloat16()
    torch.testing.assert_close(absorbed[..., :256], expected)
    assert not absorbed[..., 256:].any()
    latent = torch.cat((torch.zeros(2, 8, 256), torch.ones(2, 8, 256)), -1).bfloat16()
    values = ref.value_project(latent, weights.flatten(0, 1))
    torch.testing.assert_close(values, expected + 1)
