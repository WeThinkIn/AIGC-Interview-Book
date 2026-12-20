class Solution:
    def sumEvenAfterQueries(self, nums, queries):
        total = sum(x for x in nums if x % 2 == 0)
        out = []
        for v, i in queries:
            old = nums[i]
            if old % 2 == 0:
                total -= old
            nums[i] += v
            if nums[i] % 2 == 0:
                total += nums[i]
            out.append(total)
        return out
