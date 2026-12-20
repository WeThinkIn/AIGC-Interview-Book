class Solution:
    def secondHighest(self, s):
        seen = 0
        for c in s:
            if "0" <= c <= "9":
                seen |= 1 << (ord(c) - 48)
        if seen:
            seen ^= 1 << (seen.bit_length() - 1)
        return seen.bit_length() - 1
