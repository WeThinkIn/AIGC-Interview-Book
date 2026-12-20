from collections import Counter


class Solution:
    def numRabbits(self, answers):
        total = 0
        for x, count in Counter(answers).items():
            total += (count + x) // (x + 1) * (x + 1)
        return total
