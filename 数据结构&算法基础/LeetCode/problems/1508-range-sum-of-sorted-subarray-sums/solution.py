class Solution:
    def rangeSum(self, nums, n, left, right):
        def stats(bound):
            curr = weight = cnt = total = l = 0
            for r, v in enumerate(nums):
                curr += v
                weight += (r - l + 1) * v
                while curr > bound:
                    weight -= curr
                    curr -= nums[l]
                    l += 1
                cnt += r - l + 1
                total += weight
            return cnt, total

        def prefix(k):
            if not k:
                return 0
            lo, hi = min(nums), sum(nums)
            while lo < hi:
                mid = (lo + hi) // 2
                if stats(mid)[0] >= k:
                    hi = mid
                else:
                    lo = mid + 1
            count, total = stats(lo)
            return total - lo * (count - k)

        return (prefix(right) - prefix(left - 1)) % 1000000007
