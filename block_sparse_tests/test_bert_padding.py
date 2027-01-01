from pathlib import Path
from runpy import run_path

import torch


# Exercise the pure PyTorch helper without loading the CUDA extension.
padding = run_path(str(Path(__file__).resolve().parents[1] / "block_sparse_attn" / "bert_padding.py"))
index_first_axis_residual = padding["index_first_axis_residual"]


def test_residual_sum_backward():
    x = torch.randn(3, 2, requires_grad=True)
    rows = torch.tensor([2, 0, 2])
    selected, residual = index_first_axis_residual(x, rows)
    (selected.sum() + residual.sum()).backward()
    torch.testing.assert_close(x.grad, torch.tensor([[2., 2.], [1., 1.], [3., 3.]]))


def test_backward_preserves_supplied_residual_gradient():
    x = torch.randn(3, 2, requires_grad=True)
    selected, residual = index_first_axis_residual(x, torch.tensor([1]))
    incoming = torch.ones_like(x)
    torch.autograd.backward((selected, residual), (torch.ones_like(selected), incoming))
    torch.testing.assert_close(incoming, torch.ones_like(x))
    torch.testing.assert_close(x.grad, torch.tensor([[1., 1.], [2., 2.], [1., 1.]]))
