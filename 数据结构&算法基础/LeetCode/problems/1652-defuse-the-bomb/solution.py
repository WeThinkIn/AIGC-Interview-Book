class Solution:
    def decrypt(self, code, k):
        n = len(code)
        if not k:
            return [0] * n
        start = 1 if k > 0 else n + k
        width = abs(k)
        total = sum(code[(start + j) % n] for j in range(width))
        ans = []
        for i in range(n):
            ans.append(total)
            total += code[(start + i + width) % n] - code[(start + i) % n]
        return ans
