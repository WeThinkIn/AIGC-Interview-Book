class Solution:
    def findDifferentBinaryString(self, nums):
        return "".join("1" if row[i] == "0" else "0" for i, row in enumerate(nums))
