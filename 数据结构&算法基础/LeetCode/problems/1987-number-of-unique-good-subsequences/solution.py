class Solution:
    def numberOfUniqueGoodSubsequences(self, binary):
        zero = one = 0
        seen = False
        for c in binary:
            if c == "0":
                zero = (zero + one) % 1000000007
                seen = True
            else:
                one = (zero + one + 1) % 1000000007
        return (zero + one + seen) % 1000000007
