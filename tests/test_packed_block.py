# SPDX-License-Identifier: Apache-2.0
"""End-to-end checks for the packed training interfaces."""
import pytest
import torch
import torch.nn.functional as F
from snngrow.experimental import (
    PackedBatchNorm2d, PackedConv2d, PackedDropout, PackedIFCell, PackedPLIFCell,
    PackedResidual, PackedSpikes, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="requires CUDA extension")


def test_extended_probe():
    """Direct native probe with CPU oracles for Compute Sanitizer."""
    ext = cuda_extension()
    for c, o, h, w, groups in ((5, 7, 8, 128, 1), (6, 10, 9, 13, 2),
                                (3, 6, 15, 19, 3), (4, 8, 32, 64, 2)):
        shape = (1, c, h, w)
        x = torch.rand(shape) < .11
        f = torch.randint(-4,5,(o,c//groups,3,3)).float()
        params = ((1,1), (1,1), (1,1), groups)
        b = ext.pack_cuda(x.cuda())
        y = ext.packed_conv2d_cuda(b,f.cuda(),shape,*params)
        dy = torch.randint(-3,4,y.shape).float()
        dw = ext.packed_conv2d_dw_cuda(b,dy.cuda(),shape,(3,3),*params)
        torch.testing.assert_close(y.cpu(), F.conv2d(x.float(),f,padding=1,groups=groups))
        expected = torch.nn.grad.conv2d_weight(x.float(),f.shape,dy,padding=1,groups=groups)
        torch.testing.assert_close(dw.cpu(), expected)
    for m,k,n in ((17,1056,36), (13,1024,64), (129,1024,1024)):
        x = torch.zeros(m,k,dtype=torch.bool)
        x[::5] = True
        x[-1,-1] = True
        w = torch.ones(n,k,device="cuda")
        b = ext.pack_cuda(x.cuda())
        for weight in (w, w.t().contiguous().t()):
            y = ext.packed_linear_cuda(b,weight,m)
            torch.testing.assert_close(y.cpu(), x.float().sum(1,keepdim=True).expand(m,n))
    for shape in ((2,3,7,13),(8,3,32,32)):
        x = torch.randn(*shape,device="cuda",requires_grad=True)
        p, _ = PackedIFCell(backend="cuda")(x)
        bn = PackedBatchNorm2d(3,device="cuda",backend="cuda")
        v = bn(p)
        cell = PackedPLIFCell(device="cuda",backend="cuda")
        q, s = cell(v)
        r = PackedDropout(.25,backend="cuda")(q)
        y = PackedResidual("ADD",backend="cuda")(p,r)
        (y.mean() + s.mean()).backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(cell.w.grad)
        bn.eval()
        assert torch.isfinite(bn(p.detach())).all()


def test_block_matches_spikingjelly(monkeypatch):
    sj = pytest.importorskip("spikingjelly.activation_based.neuron")
    surrogate = pytest.importorskip("spikingjelly.activation_based.surrogate")
    # Equal input and state equations on both paths. Use non-dyadic thresholds
    # away from exact ties after normalization.
    torch.manual_seed(617)
    conv = PackedConv2d(4,4,3,padding=1,groups=2,bias=False,device="cuda",backend="cuda")
    bn = PackedBatchNorm2d(4,device="cuda",backend="cuda")
    cell = PackedPLIFCell(v_threshold=.333,v_reset=None,device="cuda",backend="cuda")
    integrate = PackedIFCell(v_threshold=.37,backend="cuda")
    mask = torch.rand(2,4,15,17,device="cuda") > .25
    keep = PackedSpikes.from_bool(mask)
    drop = PackedDropout(.25,backend="cuda")
    join = PackedResidual("ADD",backend="cuda")
    dense = torch.nn.Conv2d(4,4,3,padding=1,groups=2,bias=False,device="cuda")
    ref_norm = torch.nn.BatchNorm2d(4,device="cuda")
    with torch.no_grad():
        conv.weight.copy_(torch.randint_like(conv.weight,-5,6)/16)
        dense.load_state_dict(conv.state_dict())
    ref_cell = sj.ParametricLIFNode(init_tau=2.,v_threshold=.333,v_reset=None,
                surrogate_function=surrogate.Sigmoid(alpha=4.)).cuda()
    ref_if = sj.IFNode(v_threshold=.37,surrogate_function=surrogate.Sigmoid(alpha=4.)).cuda()
    monkeypatch.setattr(PackedSpikes,"unpack",lambda *_:pytest.fail("unpacked an edge"))
    monkeypatch.setattr(cuda_extension(),"unpack_cuda",lambda *_:pytest.fail("unpacked an edge"))
    x = torch.rand(3,2,4,15,17,device="cuda") < .25
    a, b = None, None
    ys, expected = [], []
    for frame in x:
        p,a = integrate(conv(PackedSpikes.from_bool(frame)),a)
        q,b = cell(bn(p), b)
        ys.append(join(p,drop(q,mask=keep)))
        u = ref_if(dense(frame.float()))
        v = ref_cell(ref_norm(u))
        expected.append(u + v * mask)
    y, ref = torch.stack(ys),torch.stack(expected)
    torch.testing.assert_close(y,ref,atol=0,rtol=0)
    params = (conv.weight, bn.weight, bn.bias, cell.w)
    controls = (dense.weight, ref_norm.weight, ref_norm.bias, ref_cell.w)
    dy = torch.randn_like(y)/100
    grads = torch.autograd.grad(y,params,dy)
    oracle = torch.autograd.grad(ref,controls,dy)
    torch.testing.assert_close(grads, oracle, atol=2e-5, rtol=2e-4)
    for g in grads:
        assert torch.isfinite(g).all() and g.abs().max() > 0
