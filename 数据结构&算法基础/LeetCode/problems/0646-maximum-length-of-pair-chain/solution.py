class Solution:
    def findLongestChain(self, pairs):
        last = float("-inf")
        length = 0
        for a, b in sorted(pairs, key=lambda p: p[1]):
            if a > last:
                length += 1
                last = b
        return length
