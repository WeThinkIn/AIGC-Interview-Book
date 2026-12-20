class Solution:
    def lexicalOrder(self, n):
        out = []
        x = 1
        for _ in range(n):
            out.append(x)
            if x * 10 <= n:
                x *= 10
            else:
                while x % 10 == 9 or x >= n:
                    x //= 10
                x += 1
        return out
