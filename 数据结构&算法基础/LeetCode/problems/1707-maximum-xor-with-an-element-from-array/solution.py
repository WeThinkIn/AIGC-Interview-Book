from bisect import bisect_right, bisect_left


class Solution:
    def maximizeXor(self, nums, queries):
        data = sorted(set(nums))
        ans = []
        for x, m in queries:
            l, r = 0, bisect_right(data, m)
            if not r:
                ans.append(-1)
                continue
            prefix = 0
            for shift in range(29, -1, -1):
                if r - l == 1:
                    break
                bit = 1 << shift
                mid = bisect_left(data, prefix + bit, l, r)
                if mid == l or (mid < r and not x & bit):
                    prefix += bit
                    l = mid
                else:
                    r = mid
            ans.append(x ^ data[l])
        return ans
