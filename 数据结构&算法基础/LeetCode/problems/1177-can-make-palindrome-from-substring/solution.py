class Solution:
    def canMakePaliQueries(self, s, queries):
        masks = [0]
        p = 0
        for c in s:
            p ^= 1 << (ord(c) - 97)
            masks.append(p)
        return [(masks[r + 1] ^ masks[l]).bit_count() // 2 <= k for l, r, k in queries]
