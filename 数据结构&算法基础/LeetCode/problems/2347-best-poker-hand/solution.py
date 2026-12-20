from collections import Counter


class Solution:
    def bestHand(self, ranks, suits):
        if len(set(suits)) == 1:
            return "Flush"
        largest = max(Counter(ranks).values())
        if largest >= 3:
            return "Three of a Kind"
        if largest == 2:
            return "Pair"
        return "High Card"
