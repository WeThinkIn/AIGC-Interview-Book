class Solution:
    def minimizeXor(self, num1, num2):
        delta = num2.bit_count() - num1.bit_count()
        x = num1
        while delta < 0:
            x &= x - 1
            delta += 1
        while delta > 0:
            x |= x + 1
            delta -= 1
        return x
