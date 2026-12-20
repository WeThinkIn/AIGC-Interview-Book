class Solution:
    def winnerOfGame(self, colors):
        adv = 0
        for i in range(2, len(colors)):
            if colors[i] == colors[i - 1] == colors[i - 2]:
                adv += 1 if colors[i] == "A" else -1
        return adv > 0
