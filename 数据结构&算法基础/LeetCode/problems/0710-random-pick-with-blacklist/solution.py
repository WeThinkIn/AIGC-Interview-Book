from random import randrange


class Solution:
    def __init__(self, n, blacklist):
        self.bound = n - len(blacklist)
        forbidden = set(blacklist)
        self.replacement = {}
        nxt = self.bound
        for x in blacklist:
            if x < self.bound:
                while nxt in forbidden:
                    nxt += 1
                self.replacement[x] = nxt
                nxt += 1

    def pick(self):
        x = randrange(self.bound)
        return self.replacement.get(x, x)
