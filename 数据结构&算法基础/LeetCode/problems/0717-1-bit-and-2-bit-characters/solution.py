class Solution:
    def isOneBitCharacter(self, bits):
        i = len(bits) - 2
        while i >= 0 and bits[i]:
            i -= 1
        return (len(bits) - 2 - i) % 2 == 0
