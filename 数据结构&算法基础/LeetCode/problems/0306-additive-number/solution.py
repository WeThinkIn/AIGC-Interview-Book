class Solution:
    def isAdditiveNumber(self, num):
        n = len(num)
        for i in range(1, (n - 1) // 2 + 1):
            if i > 1 and num[0] == "0":
                break
            for j in range(i + 1, n):
                if (num[i] == "0" and j > i + 1) or n - j < max(i, j - i):
                    break
                a, b = int(num[:i]), int(num[i:j])
                pos = j
                while pos < n:
                    c = a + b
                    text = str(c)
                    if not num.startswith(text, pos):
                        break
                    a, b = b, c
                    pos += len(text)
                if pos == n:
                    return True
        return False
