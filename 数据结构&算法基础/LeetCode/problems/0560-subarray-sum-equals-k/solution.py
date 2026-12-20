class Solution:
    def subarraySum(self, nums: list[int], k: int) -> int:
        count = {0: 1}
        prefix = answer = 0
        for value in nums:
            prefix += value
            answer += count.get(prefix - k, 0)
            count[prefix] = count.get(prefix, 0) + 1
        return answer
