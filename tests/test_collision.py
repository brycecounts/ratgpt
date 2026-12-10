import unittest

import torch
from ratgpt import collision as rat
from ratgpt.config import CONTEXT
from ratgpt.data import Corpus, batch
from ratgpt.model import RatGPT


def reference(a, b):
    qa, sa = rat.quant(a)
    qb, sb = rat.quant(b)
    return (qa.float() @ qb.float()) * sa * sb


class CollisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        rat.KNOCKOUT = False
        rat.CAPTURE = False

    def tearDown(self):
        rat.KNOCKOUT = False
        rat.CAPTURE = False

    def test_truth_table(self):
        for a in (0, 1):
            for b in (0, 1):
                x = torch.tensor([[float(a)]])
                y = torch.tensor([[float(b)]])
                self.assertAlmostEqual(rat.rat_kernel(x, y, count=False).item(), a * b, places=5)

    def test_signed_broadcast_products(self):
        for shapes in [((3, 7), (7, 5)), ((3, 4, 7), (3, 7, 5)), ((2, 1, 4, 7), (1, 3, 7, 5))]:
            a, b = (torch.randn(*shape) for shape in shapes)
            torch.testing.assert_close(rat.rat_kernel(a, b, count=False), reference(a, b), atol=2e-5, rtol=2e-5)

    def test_backward_products(self):
        a = torch.randn(3, 4, 7, requires_grad=True)
        b = torch.randn(7, 5, requires_grad=True)
        grad = torch.randn(3, 4, 5)
        rat.mm(a, b, 'test').backward(grad)
        torch.testing.assert_close(a.grad, reference(grad, b.T), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(b.grad, reference(a.transpose(-1, -2), grad).sum(0), atol=2e-5, rtol=2e-5)

    def test_knockout(self):
        a = torch.randn(4, 7)
        b = torch.randn(7, 5)
        rat.KNOCKOUT = True
        self.assertEqual(torch.count_nonzero(rat.rat_kernel(a, b, count=False)).item(), 0)

    def test_transformer(self):
        corpus = Corpus()
        V = len(corpus.vocab)
        model = RatGPT(V)
        x, y = batch(corpus.train, bs=2)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, CONTEXT, V))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2579)


if __name__ == '__main__':
    unittest.main()
