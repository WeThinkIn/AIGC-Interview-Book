class Solution:
    def findGoodStrings(self, n, s1, s2, evil):
        mod = 1000000007
        m = len(evil)
        pi = [0] * m
        trans = []
        for i, ch in enumerate(evil):
            c = ord(ch) - 97
            row = trans[pi[i - 1]].copy() if i else [0] * 26
            if i:
                pi[i] = row[c]
            row[c] = i + 1
            trans.append(row)
        ways = [[1] * m + [0]]
        for l in range(n):
            prev = ways[-1]
            ways.append([sum(prev[j] for j in row) % mod for row in trans] + [0])

        def less(s):
            ans = state = 0
            for i, ch in enumerate(s):
                c = ord(ch) - 97
                row = trans[state]
                rem = ways[n - i - 1]
                ans += sum(rem[j] for j in row[:c])
                state = row[c]
                if state == m:
                    break
            return ans

        return (less(s2) - less(s1) + int(evil not in s2)) % mod
