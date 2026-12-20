class Solution:
    def sequenceReconstruction(self, nums, sequences):
        n = len(nums)
        position = [0] * (n + 1)
        for i, x in enumerate(nums):
            position[x] = i
        forced = bytearray(n)
        seen = bytearray(n)
        for seq in sequences:
            last = -2
            for x in seq:
                i = position[x]
                if i <= last:
                    return False
                seen[i] = 1
                if last + 1 == i:
                    forced[i] = 1
                last = i
        return all(seen) and all(forced[1:])
