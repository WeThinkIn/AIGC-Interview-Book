from collections import Counter


class Solution:
    def minChanges(self, nums, k):
        groups = [Counter(nums[i::k]) for i in range(k)]
        size = 1 << max(nums).bit_length()
        dp = [-len(nums)] * size
        dp[0] = 0
        for group in groups:
            nxt = [max(dp)] * size
            for x, c in group.items():
                for j, v in enumerate(dp):
                    if v + c > nxt[j ^ x]:
                        nxt[j ^ x] = v + c
            dp = nxt
        return len(nums) - dp[0]
