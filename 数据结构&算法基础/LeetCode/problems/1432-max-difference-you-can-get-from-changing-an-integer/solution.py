class Solution:
    def maxDiff(self, num):
        s = str(num)
        hi = s
        for c in s:
            if c != "9":
                hi = s.replace(c, "9")
                break
        lo = s
        if s[0] != "1":
            lo = s.replace(s[0], "1")
        else:
            for c in s[1:]:
                if c not in "01":
                    lo = s.replace(c, "0")
                    break
        return int(hi) - int(lo)
