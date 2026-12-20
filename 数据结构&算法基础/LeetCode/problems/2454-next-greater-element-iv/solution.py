class Solution:
    def secondGreaterElement(self, nums):
        first = []
        second = []
        ans = [-1] * len(nums)
        for i, x in enumerate(nums):
            while second and nums[second[-1]] < x:
                ans[second.pop()] = x
            j = len(first)
            while j and nums[first[j - 1]] < x:
                j -= 1
            if j < len(first):
                second.extend(first[j:])
                del first[j:]
            first.append(i)
        return ans
