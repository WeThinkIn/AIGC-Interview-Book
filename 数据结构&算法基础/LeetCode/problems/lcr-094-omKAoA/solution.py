class Solution:
    def minCut(self, s):
        n = len(s)
        if s == s[::-1]:
            return 0
        cuts = list(range(-1, n))
        for mid in range(n):
            for left, right in ((mid, mid), (mid - 1, mid)):
                while left >= 0 and right < n and s[left] == s[right]:
                    cand = cuts[left] + 1
                    if cand < cuts[right + 1]:
                        cuts[right + 1] = cand
                    left -= 1
                    right += 1
        return cuts[n]
