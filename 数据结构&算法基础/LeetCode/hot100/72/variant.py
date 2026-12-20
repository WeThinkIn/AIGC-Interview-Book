class Solution:
    def minDistance(self, word1, word2):
        if len(word1) > len(word2):
            word1, word2 = word2, word1
        m = len(word1)
        if not m:
            return len(word2)
        positions = {}
        for i, c in enumerate(word1):
            positions[c] = positions.get(c, 0) | (1 << i)
        mask = (1 << m) - 1
        high = 1 << (m - 1)
        positive, negative = mask, 0
        distance = m
        for ch in word2:
            matches = positions.get(ch, 0)
            vertical = matches | negative
            horizontal = (((matches & positive) + positive) ^ positive) | matches
            plus = negative | ~(horizontal | positive)
            minus = positive & horizontal
            if plus & high:
                distance += 1
            if minus & high:
                distance -= 1
            plus = (plus << 1) | 1
            minus <<= 1
            positive = (minus | ~(vertical | plus)) & mask
            negative = plus & vertical
        return distance
