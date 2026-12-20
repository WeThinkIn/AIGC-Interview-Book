class Solution:
    def longestPalindromeSubseq(self, s):
        masks = {}
        for i, c in enumerate(reversed(s)):
            masks[c] = masks.get(c, 0) | (1 << i)
        bits = 0
        for c in s:
            matches = bits | masks[c]
            bits = matches & ~(matches - ((bits << 1) | 1))
        return bits.bit_count()
