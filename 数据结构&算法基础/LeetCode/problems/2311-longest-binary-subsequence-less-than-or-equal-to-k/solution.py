class Solution:
    def longestSubsequence(self, s, k):
        zeros = s.count("0")
        value = ones = 0
        for j in range(min(len(s), k.bit_length())):
            if s[-1 - j] == "1":
                value |= 1 << j
                if value > k:
                    break
                ones += 1
        return zeros + ones
