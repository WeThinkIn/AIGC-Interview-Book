class Solution:
    def divisibilityArray(self, word, m):
        rem = 0
        ans = []
        for c in word:
            rem = (rem * 10 + ord(c) - 48) % m
            ans.append(int(rem == 0))
        return ans
