from collections import Counter


class Solution:
    def generatePalindromes(self, s):
        counts = Counter(s)
        mid = "".join(c for c, v in counts.items() if v % 2)
        if len(mid) > 1:
            return []
        pairs = {c: v // 2 for c, v in counts.items() if v >= 2}
        half = len(s) // 2
        ans = []
        cur = []

        def dfs():
            if len(cur) == half:
                left = "".join(cur)
                ans.append(left + mid + left[::-1])
                return
            for c in pairs:
                if pairs[c]:
                    pairs[c] -= 1
                    cur.append(c)
                    dfs()
                    cur.pop()
                    pairs[c] += 1

        dfs()
        return ans
