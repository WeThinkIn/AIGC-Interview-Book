from random import choice


class Solution:
    def __init__(self, nums):
        self.positions = {}
        for i, v in enumerate(nums):
            self.positions.setdefault(v, []).append(i)

    def pick(self, target):
        return choice(self.positions[target])
