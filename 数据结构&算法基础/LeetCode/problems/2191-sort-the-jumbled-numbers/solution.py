class Solution:
    def sortJumbled(self, mapping, nums):
        table = str.maketrans("0123456789", "".join(map(str, mapping)))
        return sorted(nums, key=lambda x: int(str(x).translate(table)))
