class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        triples = []
        for i in range(len(nums) - 2):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] > 0:
                break
            if a + nums[-1] + nums[-2] < 0:
                continue
            lo, hi = i + 1, len(nums) - 1
            while lo < hi:
                b, c = nums[lo], nums[hi]
                total = a + b + c
                if total == 0:
                    triples.append([a, b, c])
                if total <= 0:
                    while lo < hi and nums[lo] == b:
                        lo += 1
                if total >= 0:
                    while lo < hi and nums[hi] == c:
                        hi -= 1
        return triples
