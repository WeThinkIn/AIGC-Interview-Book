class Solution:
    def longestMirrorSubsequence(self, nums: list[int]) -> int:
        n = len(nums)
        # 选取的个数相同时，每个数加 20 不会改变两边和是否相等。
        suffix = [None] * (n + 1)
        suffix[n] = [1]
        for i in range(n - 1, -1, -1):
            shift = nums[i] + 20
            old = suffix[i + 1]
            row = old + [0]
            for k, bits in enumerate(old, 1):
                row[k] |= bits << shift
            suffix[i] = row

        left = [1]
        best = 1
        for i, value in enumerate(nums):
            # 偶数长度以 i 为右半起点，奇数长度让 i 成为中点。
            for k in range(min(i, n - i), (best - 1) // 2, -1):
                if i + k < n and left[k] & suffix[i + 1][k]:
                    best = max(best, 2 * k + 1)
                    break
                if left[k] & suffix[i][k]:
                    best = max(best, 2 * k)
                    break
            left.append(0)
            for k in range(i + 1, 0, -1):
                left[k] |= left[k - 1] << (value + 20)
        return best
