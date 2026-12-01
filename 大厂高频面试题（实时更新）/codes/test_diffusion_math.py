import unittest

import torch

from diffusion_math import DDPMSchedule


class DiffusionTests(unittest.TestCase):
    def test_forward_and_posterior_against_scalar_formula(self):
        beta = torch.tensor([0.05, 0.1, 0.2], dtype=torch.float64)
        schedule = DDPMSchedule(beta)
        clean = torch.tensor(
            [[1.2, -0.7], [0.4, 1.1], [-1.3, 0.0]], dtype=torch.float64
        )
        noise = torch.tensor(
            [[0.3, 0.9], [-0.2, 0.4], [0.8, -0.6]], dtype=torch.float64
        )
        steps = torch.arange(3)
        noisy = schedule.add_noise(clean, steps, noise)
        mean = schedule.reverse_step(noisy, steps, noise, torch.zeros_like(noise))
        previous = 1.0
        for index, value in enumerate(beta.tolist()):
            alpha = 1 - value
            cumulative = previous * alpha
            expected_noisy = (
                cumulative**0.5 * clean[index] + (1 - cumulative) ** 0.5 * noise[index]
            )
            torch.testing.assert_close(noisy[index], expected_noisy)
            expected_mean = (
                previous**0.5 * value / (1 - cumulative) * clean[index]
                + alpha**0.5 * (1 - previous) / (1 - cumulative) * noisy[index]
            )
            torch.testing.assert_close(mean[index], expected_mean)
            previous = cumulative
        final = schedule.reverse_step(
            noisy[:1], steps[:1], noise[:1], torch.full_like(noise[:1], 999.0)
        )
        torch.testing.assert_close(final, clean[:1])


if __name__ == "__main__":
    unittest.main()
