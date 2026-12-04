from concurrent.futures import ThreadPoolExecutor
import unittest

from sliding_window import SlidingWindow


class SlidingWindowTests(unittest.TestCase):
    def test_concurrent_admission(self):
        limiter = SlidingWindow(13, 100, clock=lambda: 0)
        with ThreadPoolExecutor(max_workers=16) as pool:
            self.assertEqual(sum(pool.map(lambda _: limiter.allow(), range(1000))), 13)

    def test_boundary_and_rejection(self):
        now = [0]
        limiter = SlidingWindow(2, 100, clock=lambda: now[0])
        self.assertTrue(limiter.allow())
        now[0] = 1
        self.assertTrue(limiter.allow())
        now[0] = 99
        self.assertFalse(limiter.allow())
        now[0] = 100
        self.assertTrue(limiter.allow())  # The admission at zero expires exactly here.
        self.assertFalse(limiter.allow())
        now[0] = 101
        self.assertTrue(limiter.allow())  # Rejection at 99 did not extend the window.
        now[0] = 1000
        self.assertTrue(limiter.allow())
        self.assertEqual(len(limiter._times), 1)

    def test_invalid_configuration(self):
        for limit, window in [(0, 1), (1, 0), (-1, 10), (True, 10), (1, 1.5)]:
            with self.assertRaises(ValueError):
                SlidingWindow(limit, window)


if __name__ == "__main__":
    unittest.main()
