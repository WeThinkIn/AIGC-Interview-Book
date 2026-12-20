class Solution:
    def restoreIpAddresses(self, s):
        n = len(s)
        if n < 4 or n > 12:
            return []

        def valid(x):
            return len(x) == 1 or (x[0] != "0" and (len(x) == 2 or x <= "255"))

        ans = []
        for i in range(max(1, n - 9), min(3, n - 3) + 1):
            a = s[:i]
            if not valid(a):
                continue
            for j in range(max(i + 1, n - 6), min(i + 3, n - 2) + 1):
                b = s[i:j]
                if not valid(b):
                    continue
                for k in range(max(j + 1, n - 3), min(j + 3, n - 1) + 1):
                    c, d = s[j:k], s[k:]
                    if valid(c) and valid(d):
                        ans.append(".".join((a, b, c, d)))
        return ans
