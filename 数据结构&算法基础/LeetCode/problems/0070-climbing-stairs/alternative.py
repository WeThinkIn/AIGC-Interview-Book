class Solution:
    def climbStairs(self, n: int) -> int:
        # 处理完二进制前缀 p 后，a 和 b 分别为 F(p) 和 F(p+1)。
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            even = a * (2 * b - a)
            odd = a * a + b * b
            if (n >> i) & 1:
                a, b = odd, even + odd
            else:
                a, b = even, odd
        return b
