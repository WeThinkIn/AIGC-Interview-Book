class Solution:
    def calculateMinimumHP(self, dungeon):
        n = len(dungeon[0])
        need = [float("inf")] * (n + 1)
        need[n - 1] = 1
        for row in reversed(dungeon):
            for j in range(n - 1, -1, -1):
                value = min(need[j], need[j + 1]) - row[j]
                need[j] = max(1, value)
        return need[0]
