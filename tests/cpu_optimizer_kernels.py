"""CPU references for CUDA-only Muon kernels; production optimizer logic is unchanged."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


def kernel_references():
    source = Path(__file__).resolve().parents[1] / "training" / "kernels.py"
    tree = ast.parse(source.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "polar_express_coeffs" for t in node.targets):
            nodes.append(node)
        if isinstance(node, ast.FunctionDef) and node.name in {"polar_express", "apply_normuon_variance_reduction", "normuon_matrix_norm"}:
            node.decorator_list = []
            nodes.append(node)
    def xxt(x, out):
        torch.matmul(x, x.mT, out=out)
    def ba(a, alpha, beta, out):
        torch.baddbmm(a, a, a, beta=beta, alpha=alpha, out=out)
    scope = dict(torch=torch, Tensor=torch.Tensor, XXT=xxt, ba_plus_cAA=ba)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
    def cautious(p, mantissa, grad, wd, lr):
        # CPU lacks the CUDA UInt32 bitwise kernels; preserve the same bit layout.
        raw = ((p.to(torch.int64) << 16) | mantissa.to(torch.int64)).to(torch.int32)
        precise = raw.view(torch.float32)
        mask = grad.float() * precise >= 0
        precise.copy_(precise - precise * mask * wd * lr - grad.float() * lr)
        bits = raw.to(torch.int64) & 0xffffffff
        p.copy_((bits >> 16).to(torch.uint16))
        mantissa.copy_(bits.to(torch.uint16))
    return SimpleNamespace(polar_express=scope["polar_express"],
                           variance_reduction=scope["apply_normuon_variance_reduction"],
                           cautious_update=cautious)
