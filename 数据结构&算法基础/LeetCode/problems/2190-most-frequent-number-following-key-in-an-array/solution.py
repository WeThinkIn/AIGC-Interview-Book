from collections import Counter


class Solution:
    def mostFrequent(self, nums, key):
        freq = Counter(nums[i + 1] for i in range(len(nums) - 1) if nums[i] == key)
        return freq.most_common(1)[0][0]
