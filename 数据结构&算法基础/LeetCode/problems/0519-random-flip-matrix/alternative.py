from random import randrange


class Solution:
    def __init__(self, m, n):
        self.size = m * n
        self.n = n
        self.reset()

    def flip(self):
        j = randrange(self.remaining)
        self.remaining -= 1
        value = self.swap.get(j, j)
        self.swap[j] = self.swap.get(self.remaining, self.remaining)
        return [value // self.n, value % self.n]

    def reset(self):
        self.remaining = self.size
        self.swap = {}
