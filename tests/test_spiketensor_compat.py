# SPDX-License-Identifier: Apache-2.0
"""Legacy byte-bool spike values, gradients and stateful resets."""
from contextlib import redirect_stdout
import io
from itertools import product
import unittest

import torch

from snngrow.base import SpikeTensor
from snngrow.base.neuron import IFNode, LIFNode
from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.base.surrogate.ATan import ATan


class SpikeTensorCompatibility(unittest.TestCase):
    def test_atan_backward(self):
        for spike_out in (False, True):
            x = torch.tensor([-1., 0., 0.25], requires_grad=True)
            ATan(spike_out=spike_out)(x).sum().backward()
            torch.testing.assert_close(x.grad, 1 / (1 + (torch.pi * x.detach()).square()))

    def test_dense_and_count(self):
        x = torch.tensor([[0., -1., 2.], [-1., -1., -1.]], requires_grad=True)
        spikes = Sigmoid(spike_out=True)(x)
        ref = Sigmoid(spike_out=False)(x)
        torch.testing.assert_close(spikes.to_dense(torch.float64), ref.double())
        torch.testing.assert_close(spikes.sum(), ref.sum())
        torch.testing.assert_close(torch.sum(spikes, dim=1, keepdim=True), ref.sum(1, True))
        with torch.no_grad():
            torch.testing.assert_close(spikes.sum(dtype=torch.int64), ref.sum(dtype=torch.int64))
        got = spikes.to_dense().square().sum() + spikes.sum() + spikes.sum(1).sum()
        want = ref.square().sum() + ref.sum() + ref.sum(1).sum()
        torch.testing.assert_close(torch.autograd.grad(got, x), torch.autograd.grad(want, x))

    def test_numeric_dispatch_is_quiet(self):
        inp = torch.tensor([[True, False], [True, True]])
        spikes = SpikeTensor(inp)
        rhs = torch.tensor([[1., 2.], [3., 4.]])
        log = io.StringIO()
        with redirect_stdout(log):
            torch.testing.assert_close(spikes * rhs, inp.float() * rhs)
            torch.testing.assert_close(spikes @ rhs, inp.float() @ rhs)
        self.assertEqual(log.getvalue(), "")

    def test_state_and_gradient_through_time(self):
        for cls, spike_out, reset, detach in product(
                (IFNode, LIFNode), (False, True), (None, 0.25), (False, True)):
            with self.subTest(node=cls, spike_out=spike_out, reset=reset, detach=detach):
                node = cls(v_reset=reset, detach_reset=detach, spike_out=spike_out,
                           surrogate_function=Sigmoid(spike_out=spike_out))
                x = torch.tensor([[1., 0., 2.], [0.5, 1.5, -1.], [0., 1., 0.5]],
                                 requires_grad=True)
                v = torch.full_like(x[0], reset or 0.)
                got = want = 0.
                for current in x:
                    y = node(current)
                    self.assertEqual(isinstance(y, SpikeTensor), spike_out)
                    values = y.to_dense() if spike_out else y
                    if cls is IFNode:
                        v = v + current
                    else:
                        v = v + (current - (v - (reset or 0.))) / 2
                    ref = Sigmoid(spike_out=False)(v - 1.)
                    gate = ref.detach() if detach else ref
                    v = v - gate if reset is None else (1 - gate) * v + gate * reset
                    torch.testing.assert_close(values, ref)
                    torch.testing.assert_close(node.v, v)
                    got = got + y.sum() + node.v.square().sum()
                    want = want + ref.sum() + v.square().sum()
                torch.testing.assert_close(torch.autograd.grad(got, x), torch.autograd.grad(want, x))
                node.reset()
                self.assertEqual(node.v, reset or 0.)

    def test_eval_and_default_surrogate(self):
        x = torch.tensor([1., 0.25, 1.5])
        torch.testing.assert_close(IFNode()(x), torch.tensor([1., 0., 1.]))
        for spike_out, reset in product((False, True), (None, 0.)):
            node = IFNode(spike_out=spike_out, v_reset=reset).eval()
            s = node(x)
            self.assertEqual(isinstance(s, SpikeTensor), spike_out)
            torch.testing.assert_close(s.to_dense() if spike_out else s, (x >= 1.).float())
            torch.testing.assert_close(node.v, torch.tensor([0., 0.25, 0.5 if reset is None else 0.]))
