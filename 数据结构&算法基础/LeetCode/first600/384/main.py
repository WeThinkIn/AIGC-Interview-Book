from random import shuffle


class Solution:
    def __init__(self, nums):
        self.original = nums.copy()

    def reset(self):
        return self.original.copy()

    def shuffle(self):
        result = self.original.copy()
        shuffle(result)
        return result
