from itertools import accumulate


class Solution:
    def maxSumTwoNoOverlap(self, nums, firstLen, secondLen):
        p = list(accumulate(nums, initial=0))

        def score(a, b):
            left = answer = 0
            for i in range(a, len(nums) - b + 1):
                left = max(left, p[i] - p[i - a])
                answer = max(answer, left + p[i + b] - p[i])
            return answer

        return max(score(firstLen, secondLen), score(secondLen, firstLen))
