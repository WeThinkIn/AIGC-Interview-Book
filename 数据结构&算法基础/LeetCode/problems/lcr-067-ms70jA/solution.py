class Solution:
    def findMaximumXOR(self, nums):
        bound = max(nums)
        answer = 0
        for shift in range(bound.bit_length() - 1, -1, -1):
            candidate = (answer << 1) | 1
            prefixes = {x >> shift for x in nums}
            answer = (
                candidate
                if any((x ^ candidate) in prefixes for x in prefixes)
                else candidate - 1
            )
        return answer
