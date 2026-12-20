class Solution:
    def numberOfWays(self, s):
        zeros = s.count("0")
        ones = len(s) - zeros
        left0 = left1 = total = 0
        for x in s:
            if x == "0":
                total += left1 * (ones - left1)
                left0 += 1
            else:
                total += left0 * (zeros - left0)
                left1 += 1
        return total
