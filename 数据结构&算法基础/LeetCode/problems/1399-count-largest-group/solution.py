class Solution:
    def countLargestGroup(self, n):
        digits = [0] * (n + 1)
        freq = [0] * (9 * len(str(n)) + 1)
        for i in range(1, n + 1):
            digits[i] = digits[i // 10] + i % 10
            freq[digits[i]] += 1
        return freq.count(max(freq))
