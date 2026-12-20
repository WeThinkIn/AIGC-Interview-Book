from itertools import accumulate


class Solution:
    def waysToSplit(self, nums):
        p = list(accumulate(nums, initial=0))
        n = len(nums)
        ans = 0
        a = b = 2
        for i in range(1, n - 1):
            if 3 * p[i] > p[n]:
                break
            a = max(a, i + 1)
            while a < n and p[a] < 2 * p[i]:
                a += 1
            b = max(b, a)
            while b < n and 2 * p[b] <= p[n] + p[i]:
                b += 1
            ans += b - a
        return ans % 1000000007
