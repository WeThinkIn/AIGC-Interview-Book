class Solution:
    def findTheLongestSubstring(self, s):
        first = [len(s)] * 32
        first[0] = -1
        bits = {"a": 1, "e": 2, "i": 4, "o": 8, "u": 16}
        mask = best = 0
        for i, c in enumerate(s):
            mask ^= bits.get(c, 0)
            if first[mask] > i:
                first[mask] = i
            elif i - first[mask] > best:
                best = i - first[mask]
        return best
