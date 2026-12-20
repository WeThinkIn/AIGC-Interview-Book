class Solution:
    def maximumSwap(self, num):
        s = list(str(num))
        right = len(s) - 1
        a = b = -1
        for i in range(right - 1, -1, -1):
            if s[i] > s[right]:
                right = i
            elif s[i] < s[right]:
                a, b = i, right
        if a >= 0:
            s[a], s[b] = s[b], s[a]
        return int("".join(s))
