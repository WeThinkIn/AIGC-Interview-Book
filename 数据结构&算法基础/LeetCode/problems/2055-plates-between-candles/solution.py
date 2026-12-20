class Solution:
    def platesBetweenCandles(self, s, queries):
        n = len(s)
        prev = [-1] * n
        nxt = [n] * n
        count = [0] * (n + 1)
        last = -1
        for i, c in enumerate(s):
            if c == "|":
                last = i
            prev[i] = last
            count[i + 1] = count[i] + (c == "*")
        last = n
        for i in range(n - 1, -1, -1):
            if s[i] == "|":
                last = i
            nxt[i] = last
        ans = []
        for l, r in queries:
            a, b = nxt[l], prev[r]
            ans.append(count[b] - count[a] if a < b else 0)
        return ans
