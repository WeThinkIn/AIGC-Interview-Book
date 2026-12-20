class Solution:
    def crackNumber(self, ciphertext):
        prev = cur = 1
        while ciphertext >= 10:
            pair = ciphertext % 100
            prev, cur = cur, cur + prev if 10 <= pair <= 25 else cur
            ciphertext //= 10
        return cur
