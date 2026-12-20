class Solution:
    def sequenceReconstruction(self, nums, sequences):
        n = len(nums)
        pos = [0] * (n + 1)
        for i, v in enumerate(nums):
            pos[v] = i
        seen = bytearray(n)
        edges = bytearray(n)
        for seq in sequences:
            last = -2
            for v in seq:
                p = pos[v]
                if p <= last:
                    return False
                seen[p] = 1
                if p == last + 1:
                    edges[p] = 1
                last = p
        return all(seen) and sum(edges) == n - 1
