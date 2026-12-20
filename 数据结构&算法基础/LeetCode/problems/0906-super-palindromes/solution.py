from math import isqrt


class Solution:
    def superpalindromesInRange(self, left, right):
        lo = int(left)
        hi = isqrt(int(right))
        first = isqrt(lo - 1) + 1
        answer = 0
        for length in range(len(str(first)), len(str(hi)) + 1):
            half = (length + 1) // 2
            for prefix in range(10 ** (half - 1), 10**half):
                s = str(prefix)
                root = int(s + s[-1 - length % 2 :: -1])
                if root > hi:
                    break
                if root >= first:
                    square = str(root * root)
                    answer += square == square[::-1]
        return answer
