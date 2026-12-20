class Solution:
    def canConvertString(self, s, t, k):
        if len(s) != len(t):
            return False
        used = [0] * 26
        for a, b in zip(s, t):
            delta = (ord(b) - ord(a)) % 26
            if delta:
                if delta + 26 * used[delta] > k:
                    return False
                used[delta] += 1
        return True
