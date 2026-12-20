class Solution:
    def longestNiceSubstring(self, s):
        def solve(lo, hi):
            chars = set(s[lo:hi])
            bad = {c for c in chars if c.swapcase() not in chars}
            if not bad:
                return s[lo:hi]
            best = ""
            for i in range(lo, hi):
                if s[i] in bad:
                    part = solve(lo, i)
                    if len(part) > len(best):
                        best = part
                    lo = i + 1
            part = solve(lo, hi)
            return part if len(part) > len(best) else best

        return solve(0, len(s))
