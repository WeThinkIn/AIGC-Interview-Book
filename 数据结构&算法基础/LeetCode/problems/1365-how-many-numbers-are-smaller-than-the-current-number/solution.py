class Solution:
    def smallerNumbersThanCurrent(self, nums):
        cnt = [0] * 101
        for x in nums:
            cnt[x] += 1
        total = 0
        for i, k in enumerate(cnt):
            cnt[i], total = total, total + k
        return [cnt[v] for v in nums]
