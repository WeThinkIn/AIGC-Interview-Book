class Solution:
    def numSubarraysWithSum(self, nums, goal):
        count = [0] * (len(nums) + 1)
        count[0] = 1
        prefix = answer = 0
        for x in nums:
            prefix += x
            if prefix >= goal:
                answer += count[prefix - goal]
            count[prefix] += 1
        return answer
