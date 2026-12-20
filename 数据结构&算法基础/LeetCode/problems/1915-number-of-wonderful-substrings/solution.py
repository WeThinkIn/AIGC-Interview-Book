class Solution:
    def wonderfulSubstrings(self, word):
        freq = [0] * 1024
        freq[0] = 1
        mask = ans = 0
        bits = [1 << i for i in range(10)]
        for c in word:
            mask ^= bits[ord(c) - 97]
            ans += freq[mask]
            for b in bits:
                ans += freq[mask ^ b]
            freq[mask] += 1
        return ans
