class Solution:
    def subStrHash(self, s, power, modulo, k, hashValue):
        factor = pow(power, k, modulo)
        value = 0
        n = len(s)
        for i in range(n - 1, -1, -1):
            value = value * power + ord(s[i]) - 96
            if i + k < n:
                value -= (ord(s[i + k]) - 96) * factor
            value %= modulo
            if i + k <= n and value == hashValue:
                ans = i
        return s[ans : ans + k]
