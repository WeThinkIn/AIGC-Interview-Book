class Solution:
    def minElements(self, nums, limit, goal):
        return (abs(goal - sum(nums)) + limit - 1) // limit
