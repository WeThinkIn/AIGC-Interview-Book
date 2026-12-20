class Solution:
    def minOperations(self, grid, x):
        a = sorted(v for row in grid for v in row)
        mid = a[len(a) // 2]
        steps = 0
        for v in a:
            q, r = divmod(abs(v - mid), x)
            if r:
                return -1
            steps += q
        return steps
