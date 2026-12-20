from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums, k):
        values = sorted(set(nums))
        n = len(values)
        tree = [0] * (2 * n)
        for x in nums:
            l = bisect_left(values, x - k) + n
            p = bisect_left(values, x) + n
            r = p
            best = 0
            while l < r:
                if l & 1:
                    best = max(best, tree[l])
                    l += 1
                if r & 1:
                    r -= 1
                    best = max(best, tree[r])
                l //= 2
                r //= 2
            value = best + 1
            while p and tree[p] < value:
                tree[p] = value
                p //= 2
        return tree[1]
