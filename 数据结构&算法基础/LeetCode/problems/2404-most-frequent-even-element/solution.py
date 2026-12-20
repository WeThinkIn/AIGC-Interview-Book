from collections import Counter


class Solution:
    def mostFrequentEven(self, nums):
        freq = Counter(x for x in nums if x % 2 == 0)
        return max(freq, key=lambda x: (freq[x], -x), default=-1)
