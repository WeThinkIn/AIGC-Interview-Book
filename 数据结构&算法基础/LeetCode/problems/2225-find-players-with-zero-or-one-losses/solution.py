from collections import Counter


class Solution:
    def findWinners(self, matches):
        losses = Counter()
        players = set()
        for winner, loser in matches:
            players.add(winner)
            losses[loser] += 1
        return [
            sorted(players - losses.keys()),
            sorted(x for x, c in losses.items() if c == 1),
        ]
