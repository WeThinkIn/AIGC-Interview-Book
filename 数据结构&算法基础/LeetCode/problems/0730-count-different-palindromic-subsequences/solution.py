class Solution:
    def countPalindromicSubsequences(self, s):
        mod = 10**9 + 7
        n = len(s)
        total = [0] * n
        by_char = {c: [0] * n for c in set(s)}
        for j, c in enumerate(s):
            row = by_char[c]
            diagonal = 0
            count = 1
            for i in range(j, -1, -1):
                if s[i] == c and i < j:
                    count = 2 + diagonal
                previous = total[i]
                total[i] = (previous - row[i] + count) % mod
                row[i] = count
                diagonal = previous
        return total[0]
