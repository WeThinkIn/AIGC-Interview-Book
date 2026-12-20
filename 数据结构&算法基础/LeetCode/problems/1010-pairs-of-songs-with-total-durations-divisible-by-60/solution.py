class Solution:
    def numPairsDivisibleBy60(self, time):
        freq = [0] * 60
        ans = 0
        for x in time:
            ans += freq[-x % 60]
            freq[x % 60] += 1
        return ans
