from collections import Counter


class Solution:
    def minimumRounds(self, tasks):
        rounds = 0
        for c in Counter(tasks).values():
            if c == 1:
                return -1
            rounds += (c + 2) // 3
        return rounds
