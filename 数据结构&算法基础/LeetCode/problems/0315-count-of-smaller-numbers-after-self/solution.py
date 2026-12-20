class Solution:
    def countSmaller(self, nums):
        ordered = sorted(set(nums))
        rank = {v: i for i, v in enumerate(ordered, 1)}
        bit = [0] * (len(ordered) + 1)
        ans = [0] * len(nums)
        for i in range(len(nums) - 1, -1, -1):
            p = rank[nums[i]]
            j = p - 1
            total = 0
            while j:
                total += bit[j]
                j -= j & -j
            ans[i] = total
            while p < len(bit):
                bit[p] += 1
                p += p & -p
        return ans
