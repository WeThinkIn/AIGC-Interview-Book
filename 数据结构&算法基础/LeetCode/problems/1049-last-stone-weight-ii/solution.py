class Solution:
    def lastStoneWeightII(self, stones):
        bits = 1
        total = sum(stones)
        for x in stones:
            bits |= bits << x
        low = (bits & ((1 << (total // 2 + 1)) - 1)).bit_length() - 1
        return total - 2 * low
