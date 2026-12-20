class Solution:
    def numSub(self, s):
        return sum(len(row) * (len(row) + 1) // 2 for row in s.split("0")) % 1000000007
