# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F
from snngrow.experimental import PackedSpikes, PackedLinear, packed_conv2d, packed_sigmoid
from snngrow.experimental._backend import cuda_extension

native = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                            reason="requires CUDA")


@native
@pytest.mark.parametrize("m,n,k", [(1,32,256), (7,96,288), (127,512,1024), (257,512,1024),
                                    (129,1024,2048), (268,512,512)])
def test_mixed_row_tiles(m, n, k):
    torch.manual_seed(m)
    x = torch.rand(m, k, device="cuda") < .01
    x[::8] = True
    x[-1, k//2:] = True
    p = PackedSpikes.from_bool(x)
    layer = PackedLinear(k,n,bias=False,device="cuda",input_major=True)
    with torch.no_grad():
        layer.weight.copy_(torch.randint_like(layer.weight,-4,5)/32)
    expected = F.linear(x.float(), layer.weight)
    torch.testing.assert_close(layer(p), expected, atol=0, rtol=0)


@native
@pytest.mark.parametrize("m,n,k", [(17,36,1056),(3,196,2048),(127,512,1024),(67,100,2016),
                                    (33,68,2080),(16,48,1568),(1,4,4096)])
def test_partial_row_major(m,n,k):
    torch.manual_seed(261)
    x = torch.rand(m,k,device="cuda") < .5
    x[-1] = False
    x[-1,-1] = True
    w = torch.randint(-3,4,(n,k),device="cuda").float()/16
    ext = cuda_extension()
    y = ext.packed_linear_cuda(ext.pack_cuda(x),w,m)
    torch.testing.assert_close(y,x.float() @ w.t(),atol=0,rtol=0)


@native
@pytest.mark.parametrize("im", [True, False])
def test_calibrated_parameter_training(im):
    torch.manual_seed(200)
    layer = PackedLinear(1024, 512, device="cuda", input_major=im)
    parameter = layer.weight
    weights = parameter.detach().clone()
    inputs = [PackedSpikes.from_bool(torch.rand(m,1024,device="cuda") < rate)
              for m, rate in [(128,.001), (127,.01)]]
    report = layer.calibrate_layout_(inputs, repeats=5, inner=4)
    assert report["input_major"] == layer.input_major
    assert report["row_us"] > 0 and report["input_major_us"] > 0
    assert layer.weight is parameter and torch.equal(parameter, weights)
    assert set(layer.state_dict()) == {"weight","bias"}
    opt = torch.optim.SGD(layer.parameters(), lr=.001)
    for p in inputs:
        out = layer(p)
        torch.testing.assert_close(out,F.linear(p.unpack().float(),layer.weight,layer.bias),
                                   atol=1e-5,rtol=1e-5)
        opt.zero_grad(set_to_none=True)
        out.sum().backward()
        opt.step()
    with pytest.raises(RuntimeError):
        layer.calibrate_layout_(inputs)
    opt.zero_grad(set_to_none=True)
    with pytest.raises(ValueError):
        layer.calibrate_layout_([])


@native
@pytest.mark.parametrize("groups,ic,oc", [(2,3,5), (4,8,16), (16,1,1), (8,1,3)])
@pytest.mark.parametrize("shape", [(2,17,19), (1,1,1), (0,3,4)])
def test_grouped_blas(groups,ic,oc,shape):
    b,h,w = shape
    x = torch.randn(b,groups*ic,h,w,device="cuda",requires_grad=True)
    filt = torch.randint(-8,9,(groups*oc,ic,1,1),device="cuda").float()/16
    dy = torch.randint(-4,5,(b,groups*oc,h,w),device="cuda").float()/32
    dy = dy.contiguous(memory_format=torch.channels_last)
    expected = torch.nn.grad.conv2d_input(x.shape, filt, dy, groups=groups)
    actual = cuda_extension().grouped_pointwise_dx_cuda(dy,filt,groups)
    torch.testing.assert_close(actual,expected)
    if b:
        y = packed_conv2d(packed_sigmoid(x),filt,groups=groups,backend="cuda")
        dx, = torch.autograd.grad(y,x,dy)
        prob = (4*x).sigmoid()
        torch.testing.assert_close(dx,expected*4*prob*(1-prob),rtol=3e-5,atol=2e-6)
