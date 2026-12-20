from math import isqrt


class Solution:
    def closestPrimes(self, left, right):
        prime = bytearray(b"\x01") * (right + 1)
        prime[:2] = b"\0\0"
        for i in range(2, isqrt(right) + 1):
            if prime[i]:
                prime[i * i :: i] = bytes((right - i * i) // i + 1)
        prev = -1
        best = right + 1
        ans = [-1, -1]
        for x in range(left, right + 1):
            if not prime[x]:
                continue
            if prev != -1 and x - prev < best:
                ans = [prev, x]
                best = x - prev
                if best <= 2:
                    break
            prev = x
        return ans
