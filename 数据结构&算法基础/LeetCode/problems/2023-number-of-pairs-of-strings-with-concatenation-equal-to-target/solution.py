from collections import Counter


class Solution:
    def numOfPairs(self, nums, target):
        freq = Counter(nums)
        ans = 0
        for i in range(1, len(target)):
            a, b = target[:i], target[i:]
            ans += freq[a] * (freq[b] - (a == b))
        return ans
