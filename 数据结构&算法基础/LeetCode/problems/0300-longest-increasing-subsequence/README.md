# 300. 最长递增子序列

[中国站原题](https://leetcode.cn/problems/longest-increasing-subsequence/) · 动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764030679/)已核对 57/57 个用例。运行时间 4 ms，击败 **92.53%**，内存 19.2 MB，击败 58.53%。 [查看同语言对比](../../官方判题.md)

求原数组中严格递增子序列的最大长度，允许跳过元素。

## 每种长度只保存最小可能结尾

tails[i] 表示长度 i+1 的递增子序列可能拥有的最小结尾。新值更大时直接追加，否则二分查找第一个大于等于它的位置并替换。

## 为什么成立

相同长度下，结尾越小，未来能接上的元素就越多。替换点左边的结尾严格更小，因此新值确实可以构成该长度的子序列。替换不会破坏更长序列已经存在的事实。

## Python 3

```python
from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums):
        tails = []
        for x in nums:
            if not tails or x > tails[-1]:
                tails.append(x)
            else:
                tails[bisect_left(tails, x)] = x
        return len(tails)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

重复值应使用左边界。tails 中各位置可能来自不同的历史序列，它本身未必是原数组的一个子序列。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 单词拆分](../0139-word-break/README.md) · [下一题 · 乘积最大子数组](../0152-maximum-product-subarray/README.md)
