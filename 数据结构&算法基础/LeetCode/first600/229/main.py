class Solution:
    def majorityElement(self, nums):
        a = b = None
        p = q = 0
        for x in nums:
            if x == a:
                p += 1
            elif x == b:
                q += 1
            elif not p:
                a, p = x, 1
            elif not q:
                b, q = x, 1
            else:
                p -= 1
                q -= 1
        return [v for v in (a, b) if v is not None and nums.count(v) > len(nums) // 3]
