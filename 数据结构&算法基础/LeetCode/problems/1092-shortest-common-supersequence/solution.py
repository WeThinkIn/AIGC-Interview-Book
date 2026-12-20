from array import array


class Solution:
    def shortestCommonSupersequence(self, str1, str2):
        m, n = len(str1), len(str2)
        dp = [array("H", [0]) * (n + 1) for _ in range(m + 1)]
        for i, x in enumerate(str1, 1):
            row = dp[i]
            prev = dp[i - 1]
            for j, y in enumerate(str2, 1):
                if x == y:
                    row[j] = prev[j - 1] + 1
                else:
                    row[j] = prev[j] if prev[j] > row[j - 1] else row[j - 1]
        out = []
        i, j = m, n
        while i and j:
            if str1[i - 1] == str2[j - 1]:
                i -= 1
                j -= 1
                out.append(str1[i])
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
                out.append(str1[i])
            else:
                j -= 1
                out.append(str2[j])
        return str1[:i] + str2[:j] + "".join(reversed(out))
