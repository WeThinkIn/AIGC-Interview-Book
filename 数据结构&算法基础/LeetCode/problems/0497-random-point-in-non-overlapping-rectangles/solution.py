from bisect import bisect_right
from random import randrange


class Solution:
    def __init__(self, rects):
        self.rects = rects
        self.ends = []
        total = 0
        for x, y, u, v in rects:
            total += (u - x + 1) * (v - y + 1)
            self.ends.append(total)

    def pick(self):
        ticket = randrange(self.ends[-1])
        i = bisect_right(self.ends, ticket)
        if i:
            ticket -= self.ends[i - 1]
        x, y, u, v = self.rects[i]
        row, col = divmod(ticket, u - x + 1)
        return [x + col, y + row]
