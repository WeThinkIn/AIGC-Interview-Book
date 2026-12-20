from bisect import bisect_left


class Solution:
    def minimumMountainRemovals(self, nums):
        def lengths(row):
            tails = []
            ans = []
            for x in row:
                j = bisect_left(tails, x)
                if j == len(tails):
                    tails.append(x)
                else:
                    tails[j] = x
                ans.append(j + 1)
            return ans

        up = lengths(nums)
        down = lengths(reversed(nums))
        return len(nums) - max(
            a + b - 1 for a, b in zip(up, reversed(down)) if a > 1 and b > 1
        )
