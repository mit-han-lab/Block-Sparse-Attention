import importlib
import sys
import types

import pytest
import torch

try:
    import block_sparse_attn_cuda  # noqa: F401
except ImportError:
    # The Python interface can be tested without building the CUDA extension.
    sys.modules.setdefault("block_sparse_attn_cuda", types.ModuleType("block_sparse_attn_cuda"))

bi = importlib.import_module("block_sparse_attn.block_sparse_attn_interface")


def _fake_forward(q, k, v, cu_seqlens_q, cu_seqlens_k, m_block_dim, n_block_dim,
                   head_mask_type, streaming_info, row_blockmask, max_seqlen_q_, max_seqlen_k_,
                   p_dropout, softmax_scale, is_causal, exact_streaming, return_softmax,
                   window_size_left, window_size_right):
    batch = cu_seqlens_q.shape[0] - 1
    out = torch.empty_like(q)
    lse = torch.empty((batch, q.shape[1], max_seqlen_q_), dtype=torch.float32, device=q.device)
    p = torch.empty((0,), dtype=q.dtype, device=q.device)
    rng = torch.empty((2,), dtype=torch.int64, device=q.device)
    return out, lse, p, rng


@pytest.mark.parametrize("head_dim", [32, 36, 40, 100])
def test_block_sparse_attn_slices_padded_head_dim(monkeypatch, head_dim):
    monkeypatch.setattr(bi, "_wrapped_block_sparse_attn_forward", _fake_forward)
    monkeypatch.setattr(bi, "_wrapped_block_sparse_attn_backward", lambda *a, **kw: None)
    total_q, heads = 8, 2
    q = torch.randn(total_q, heads, head_dim, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    cu = torch.tensor([0, total_q], dtype=torch.int32)
    head_mask_type = torch.zeros(heads, dtype=torch.int32)
    streaming_info = torch.zeros(2 * heads, dtype=torch.int32)

    out = bi.block_sparse_attn_func(
        q, k, v, cu, cu, head_mask_type, streaming_info, None, 4, 4, 0.0, is_causal=False
    )
    assert out.shape == q.shape
    out.sum().backward()
    assert q.grad.shape == q.shape
    assert k.grad.shape == q.shape
    assert v.grad.shape == q.shape
