class Solution:
    def checkInclusion(self, s1, s2):
        n = len(s1)
        if n > len(s2):
            return False
        balance = [0] * 26
        for ch in s1:
            balance[ord(ch) - 97] += 1
        needed = n
        for j, ch in enumerate(s2):
            i = ord(ch) - 97
            needed -= balance[i] > 0
            balance[i] -= 1
            if j >= n:
                i = ord(s2[j - n]) - 97
                balance[i] += 1
                needed += balance[i] > 0
            if needed == 0:
                return True
        return False
