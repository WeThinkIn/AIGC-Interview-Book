from collections import deque


class Solution:
    def deckRevealedIncreasing(self, deck):
        q = deque()
        for x in sorted(deck, reverse=True):
            q.rotate(1)
            q.appendleft(x)
        return list(q)
