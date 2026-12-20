class Solution:
    def minSubarray(self, nums, p):
        r = sum(nums) % p
        if not r:
            return 0
        latest = {0: -1}
        ans = len(nums)
        s = 0
        for i, x in enumerate(nums):
            s = (s + x) % p
            prev = latest.get((s - r) % p)
            if prev is not None:
                ans = min(ans, i - prev)
            latest[s] = i
        return -1 if ans == len(nums) else ans
