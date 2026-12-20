class Solution:
    def calculateMinimumHP(self, dungeon):
        m, n = len(dungeon), len(dungeon[0])
        for i in range(m - 1, -1, -1):
            row = dungeon[i]
            for j in range(n - 1, -1, -1):
                if i == m - 1:
                    need = 1 if j == n - 1 else row[j + 1]
                elif j == n - 1:
                    need = dungeon[i + 1][j]
                else:
                    need = min(row[j + 1], dungeon[i + 1][j])
                need -= row[j]
                row[j] = need if need > 1 else 1
        return dungeon[0][0]
