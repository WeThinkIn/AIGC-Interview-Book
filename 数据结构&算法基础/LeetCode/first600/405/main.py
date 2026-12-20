class Solution:
    def toHex(self, num):
        if num == 0:
            return "0"
        num &= 0xFFFFFFFF
        digits = "0123456789abcdef"
        seq = []
        while num:
            seq.append(digits[num & 15])
            num >>= 4
        return "".join(reversed(seq))
