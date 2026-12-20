class Solution:
    def permuteUnique(self, nums):
        ans = [[]]
        for x in nums:
            nxt = []
            for row in ans:
                for i in range(len(row) + 1):
                    nxt.append(row[:i] + [x] + row[i:])
                    if i < len(row) and row[i] == x:
                        break
            ans = nxt
        return ans
