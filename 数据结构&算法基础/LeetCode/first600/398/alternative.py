from random import choice


class Solution:
    def __init__(self, nums):
        self.index = {}
        for i, x in enumerate(nums):
            group = self.index.get(x)
            if group is None:
                self.index[x] = i
            elif type(group) is int:
                self.index[x] = [group, i]
            else:
                group.append(i)

    def pick(self, target):
        group = self.index[target]
        return group if type(group) is int else choice(group)
