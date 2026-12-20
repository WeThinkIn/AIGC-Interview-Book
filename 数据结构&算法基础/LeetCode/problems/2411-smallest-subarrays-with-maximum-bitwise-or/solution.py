class Solution:
    def smallestSubarrays(self, nums):
        n = len(nums)
        ans = [1] * n
        states = []
        for i in range(n - 1, -1, -1):
            x = nums[i]
            cur = [(x, i)]
            for bits, end in states:
                bits |= x
                if bits != cur[-1][0]:
                    cur.append((bits, end))
            states = cur
            ans[i] = cur[-1][1] - i + 1
        return ans
