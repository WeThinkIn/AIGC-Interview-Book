from random import randrange


class Solution:
    def __init__(self, nums):
        self.initial = nums.copy()

    def reset(self):
        return self.initial.copy()

    def shuffle(self):
        values = self.initial
        out = values[:1]
        for i in range(1, len(values)):
            j = randrange(i + 1)
            if i == j:
                out.append(values[i])
            else:
                out.append(out[j])
                out[j] = values[i]
        return out
