class Solution:
    def generateParenthesis(self, n: int):
        dp = [[""]]
        for size in range(1, n + 1):
            row = []
            for left in range(size):
                for a in dp[left]:
                    start = "(" + a + ")"
                    row.extend(start + b for b in dp[size - 1 - left])
            dp.append(row)
        return dp[-1]
