class Solution:
    def grayCode(self, n: int) -> list[int]:
        out = [0]
        for bit in range(n):
            high = 1 << bit
            for i in range(high - 1, -1, -1):
                out.append(out[i] | high)
        return out
