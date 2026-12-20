class Solution:
    def largestCombination(self, candidates):
        return max(
            sum((x >> i) & 1 for x in candidates)
            for i in range(max(candidates).bit_length())
        )
