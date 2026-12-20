from itertools import islice


class Solution:
    def maxSumOfThreeSubarrays(self, nums, k):
        a = sum(islice(nums, k))
        b = sum(islice(nums, k, 2 * k))
        c = sum(islice(nums, 2 * k, 3 * k))
        one, two, three = a, a + b, a + b + c
        i = 0
        pair = (0, k)
        ans = [0, k, 2 * k]
        for end in range(3 * k, len(nums)):
            a += nums[end - 2 * k] - nums[end - 3 * k]
            b += nums[end - k] - nums[end - 2 * k]
            c += nums[end] - nums[end - k]
            start = end - 3 * k + 1
            if a > one:
                i, one = start, a
            if one + b > two:
                pair, two = (i, start + k), one + b
            if two + c > three:
                ans, three = [*pair, start + 2 * k], two + c
        return ans
