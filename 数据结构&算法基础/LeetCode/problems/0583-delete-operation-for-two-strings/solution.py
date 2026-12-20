class Solution:
    def minDistance(self, word1, word2):
        if len(word1) < len(word2):
            word1, word2 = word2, word1
        masks = {}
        for i, c in enumerate(word2):
            masks[c] = masks.get(c, 0) | (1 << i)
        bits = 0
        for c in word1:
            x = masks.get(c, 0) | bits
            bits = x & ~(x - ((bits << 1) | 1))
        return len(word1) + len(word2) - 2 * bits.bit_count()
