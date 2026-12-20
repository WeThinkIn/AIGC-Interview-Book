from collections import Counter


class Solution:
    def recoverArray(self, nums):
        nums.sort()
        base = Counter(nums)
        prev = 0
        for i in range(1, len(nums) // 2 + 1):
            gap = nums[i] - nums[0]
            if gap == prev or gap % 2:
                continue
            prev = gap
            remaining = base.copy()
            ans = []
            for x in nums:
                if remaining[x] == 0:
                    continue
                if not remaining[x + gap]:
                    break
                remaining[x] -= 1
                remaining[x + gap] -= 1
                ans.append(x + gap // 2)
            else:
                return ans
