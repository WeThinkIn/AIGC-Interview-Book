class Solution:
    def minOperations(self, s):
        diff = sum((i & 1) != (c == "1") for i, c in enumerate(s))
        return min(diff, len(s) - diff)
