class Solution:
    def countSubstrings(self, s, t):
        total = 0
        for offset in range(1 - len(t), len(s)):
            i = max(0, offset)
            j = i - offset
            last = prev = i - 1
            while i < len(s) and j < len(t):
                if s[i] != t[j]:
                    prev, last = last, i
                total += last - prev
                i += 1
                j += 1
        return total
