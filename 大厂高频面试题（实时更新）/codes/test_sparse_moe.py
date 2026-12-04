"""Compare sparse dispatch with full-expert evaluation and verify gradients."""

import copy
import unittest

import torch
from sparse_moe import SparseMoE


class SparseMoETests(unittest.TestCase):
    def test_dense_oracle_output_and_gradients(self) -> None:
        torch.manual_seed(41)
        for top_k in (1, 2, 4):
            for normalize in (False, True):
                model = SparseMoE(6, 9, 4, top_k, normalize_selected=normalize).double()
                reference = copy.deepcopy(model)
                inputs = torch.randn(2, 5, 6, dtype=torch.double, requires_grad=True)
                other_inputs = inputs.detach().clone().requires_grad_()
                actual, auxiliary = model(inputs)
                flat = other_inputs.reshape(-1, 6)
                probabilities = reference.router(flat).softmax(dim=-1)
                selected = probabilities.topk(top_k, dim=-1).indices
                mask = torch.zeros_like(probabilities).scatter(1, selected, 1.0)
                gates = probabilities * mask
                if normalize:
                    gates = gates / gates.sum(dim=-1, keepdim=True)
                all_outputs = torch.stack([expert(flat) for expert in reference.experts], dim=1)
                expected = (all_outputs * gates.unsqueeze(-1)).sum(dim=1).reshape_as(inputs)
                expected_aux = (
                    4 * ((mask.mean(dim=0) / top_k) * probabilities.mean(dim=0)).sum()
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(auxiliary, expected_aux)
                (actual.square().sum() + 0.03 * auxiliary).backward()
                (expected.square().sum() + 0.03 * expected_aux).backward()
                torch.testing.assert_close(inputs.grad, other_inputs.grad)
                for parameter, other in zip(
                    model.parameters(), reference.parameters(), strict=True
                ):
                    actual_grad = (
                        torch.zeros_like(parameter)
                        if parameter.grad is None
                        else parameter.grad
                    )
                    expected_grad = (
                        torch.zeros_like(other) if other.grad is None else other.grad
                    )
                    torch.testing.assert_close(actual_grad, expected_grad)

    def test_top_one_normalization_removes_main_gate_gradient(self) -> None:
        torch.manual_seed(52)
        ordinary = SparseMoE(4, 5, 3, 1).double()
        normalized = copy.deepcopy(ordinary)
        normalized.normalize_selected = True
        inputs = torch.randn(12, 4, dtype=torch.double)
        ordinary(inputs)[0].square().sum().backward()
        normalized(inputs)[0].square().sum().backward()
        self.assertGreater(ordinary.router.weight.grad.norm().item(), 1e-8)
        self.assertLess(normalized.router.weight.grad.norm().item(), 1e-12)

    def test_empty_or_invalid_contract(self) -> None:
        with self.assertRaises(ValueError):
            SparseMoE(4, 5, 3, 4)
        model = SparseMoE(4, 5, 3, 2)
        for inputs in (torch.empty(0, 4), torch.empty(3, 5), torch.empty(4)):
            with self.assertRaises(ValueError):
                model(inputs)


if __name__ == "__main__":
    unittest.main()
