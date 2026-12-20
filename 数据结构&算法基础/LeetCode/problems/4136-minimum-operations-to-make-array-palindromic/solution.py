class Solution:
    def minOperations(self, nums: list[int]) -> int:
        parent, size = {}, {}

        def root(x):
            if x not in parent:
                parent[x], size[x] = x, 1
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        operations = 0
        for i in range(len(nums) // 2):
            a, b = nums[i], nums[-1 - i]
            if a == b:
                continue
            a, b = root(a), root(b)
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
            operations += 1
        return operations
