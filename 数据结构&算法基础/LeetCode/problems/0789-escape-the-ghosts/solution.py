class Solution:
    def escapeGhosts(self, ghosts, target):
        x, y = target
        steps = abs(x) + abs(y)
        return all(abs(i - x) + abs(j - y) > steps for i, j in ghosts)
