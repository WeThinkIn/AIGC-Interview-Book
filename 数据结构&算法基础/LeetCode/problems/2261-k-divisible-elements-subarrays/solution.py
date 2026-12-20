class Solution:
    def countDistinct(self, nums, k, p):
        root = {}
        total = 0
        for i in range(len(nums)):
            limit = k
            node = root
            for j in range(i, len(nums)):
                x = nums[j]
                if x % p == 0:
                    limit -= 1
                    if limit < 0:
                        break
                if x not in node:
                    node[x] = {}
                    total += 1
                node = node[x]
        return total
