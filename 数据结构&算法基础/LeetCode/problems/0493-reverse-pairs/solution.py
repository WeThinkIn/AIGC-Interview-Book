from bisect import bisect_right


class Solution:
    def reversePairs(self, nums):
        order = sorted(set(nums))
        rank = {v: i for i, v in enumerate(order, 1)}
        bit = [0] * (len(order) + 1)
        ans = 0
        for i, x in enumerate(nums):
            j = bisect_right(order, 2 * x)
            ans += i
            while j:
                ans -= bit[j]
                j -= j & -j
            j = rank[x]
            while j < len(bit):
                bit[j] += 1
                j += j & -j
        return ans
