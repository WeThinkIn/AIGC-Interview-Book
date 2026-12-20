from collections import Counter


class Solution:
    def divideArray(self, nums):
        return all(count % 2 == 0 for count in Counter(nums).values())
