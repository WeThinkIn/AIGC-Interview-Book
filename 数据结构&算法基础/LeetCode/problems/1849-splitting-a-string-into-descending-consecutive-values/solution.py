class Solution:
    def splitString(self, s):
        n = len(s)
        for cut in range(1, n):
            start = int(s[:cut])
            if not start:
                continue
            i = cut
            while i < n and start > 0:
                target = start - 1
                x = 0
                while i < n and (x < target or target == 0):
                    x = x * 10 + int(s[i])
                    i += 1
                    if x >= target:
                        break
                if x != target:
                    break
                if not target:
                    if not s[i:].strip("0"):
                        return True
                    break
                if i == n:
                    return True
                start = target
        return False
