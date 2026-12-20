from math import isqrt


class Solution:
    def largestPalindrome(self, n):
        if n == 1:
            return 9
        p = 10**n
        for i in range(1, 9 * p // 10 + 1):
            high = p - i
            low = int(str(high)[::-1])
            for carry in range((i - 1) ** 2 // p + 1):
                s = i + carry
                prod = low + p * carry
                disc = s * s - 4 * prod
                if disc < 0:
                    continue
                root = isqrt(disc)
                if root * root != disc or (s - root) % 2:
                    continue
                a, b = (s - root) // 2, (s + root) // 2
                if 1 <= a <= b <= 9 * p // 10:
                    return (high * p + low) % 1337
