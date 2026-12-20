class Solution:
    def canChoose(self, groups, nums):
        i = 0
        for pat in groups:
            border = [0] * len(pat)
            j = 0
            for k in range(1, len(pat)):
                while j and pat[k] != pat[j]:
                    j = border[j - 1]
                if pat[k] == pat[j]:
                    j += 1
                border[k] = j
            j = 0
            while i < len(nums) and j < len(pat):
                x = nums[i]
                i += 1
                while j and x != pat[j]:
                    j = border[j - 1]
                if x == pat[j]:
                    j += 1
            if j != len(pat):
                return False
        return True
