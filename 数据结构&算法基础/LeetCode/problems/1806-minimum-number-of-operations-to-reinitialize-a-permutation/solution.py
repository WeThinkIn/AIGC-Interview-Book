class Solution:
    def reinitializePermutation(self, n):
        if n == 2:
            return 1
        p, steps = 2, 1
        while p != 1:
            p = 2 * p % (n - 1)
            steps += 1
        return steps
