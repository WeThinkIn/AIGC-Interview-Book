from random import randrange


class Solution:
    def __init__(self, m, n):
        self.cols = n
        self.size = m * n
        self.reset()

    def flip(self):
        i = randrange(self.left)
        self.left -= 1
        value = self.moved.get(i, i)
        last = self.moved.pop(self.left, self.left)
        if i != self.left:
            self.moved[i] = last
        return list(divmod(value, self.cols))

    def reset(self):
        self.moved = {}
        self.left = self.size
