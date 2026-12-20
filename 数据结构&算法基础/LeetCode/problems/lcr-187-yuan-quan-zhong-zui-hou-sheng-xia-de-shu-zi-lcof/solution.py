class Solution:
    def iceBreakingGame(self, num, target):
        winner = 0
        for size in range(2, num + 1):
            winner = (winner + target) % size
        return winner
