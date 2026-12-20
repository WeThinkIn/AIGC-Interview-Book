from itertools import accumulate


class Solution:
    def subarraySum(self, nums: list[int], k: int) -> int:
        want = {k: 1}
        answer = 0
        lookup = want.get
        for total in accumulate(nums):
            answer += lookup(total, 0)
            target = total + k
            want[target] = lookup(target, 0) + 1
        return answer
