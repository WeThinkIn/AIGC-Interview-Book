class Solution:
    def longestCommonSubsequence(self, text1, text2):
        if len(text1) > len(text2):
            text1, text2 = text2, text1
        positions = {}
        for i, ch in enumerate(text1):
            positions[ch] = positions.get(ch, 0) | (1 << i)
        # bits 中第 i 位记录当前 DP 行从第 i 列到下一列是否增加 1。
        bits = 0
        for ch in text2:
            combined = positions.get(ch, 0) | bits
            shifted = (bits << 1) | 1
            bits = combined & ~(combined - shifted)
        return bits.bit_count()
