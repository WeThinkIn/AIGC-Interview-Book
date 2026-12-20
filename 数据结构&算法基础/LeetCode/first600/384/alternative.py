from random import sample


class Solution:
    def __init__(self, nums):
        self.data = tuple(nums)

    def reset(self):
        return list(self.data)

    def shuffle(self):
        return sample(self.data, len(self.data))
