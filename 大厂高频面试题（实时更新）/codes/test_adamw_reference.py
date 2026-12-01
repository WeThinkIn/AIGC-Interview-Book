import unittest

import torch

from adamw_reference import AdamWReference


class AdamWTests(unittest.TestCase):
    def test_multistep_against_torch_with_missing_and_zero_gradients(self):
        ours = [
            torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64, requires_grad=True)
            for _ in range(2)
        ]
        expected = [p.detach().clone().requires_grad_() for p in ours]
        settings = dict(lr=0.012, betas=(0.75, 0.93), eps=1e-5, weight_decay=0.17)
        reference = AdamWReference(ours, **settings)
        optimizer = torch.optim.AdamW(expected, foreach=False, **settings)
        for step in range(17):
            for index, (first, second) in enumerate(zip(ours, expected)):
                gradient = torch.tensor(
                    [step / 10, (-1) ** step, 0.0], dtype=torch.float64
                )
                if step % 5 == 0:
                    gradient.zero_()
                first.grad = None if index == 1 and step % 3 == 0 else gradient.clone()
                second.grad = None if first.grad is None else gradient.clone()
            reference.step()
            optimizer.step()
            for first, second in zip(ours, expected):
                torch.testing.assert_close(first, second, atol=1e-13, rtol=1e-12)

    def test_none_does_not_decay_but_zero_does(self):
        absent = torch.tensor([2.0], requires_grad=True)
        zero = absent.detach().clone().requires_grad_()
        zero.grad = torch.zeros_like(zero)
        optimizer = AdamWReference([absent, zero], lr=0.1, weight_decay=0.5)
        optimizer.step()
        self.assertEqual(absent.item(), 2.0)
        self.assertAlmostEqual(zero.item(), 1.9, places=6)
        self.assertNotIn(absent, optimizer.state)


if __name__ == "__main__":
    unittest.main()
