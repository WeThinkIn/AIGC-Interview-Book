# 673. 最长递增子序列的个数

[力扣中国站原题](https://leetcode.cn/problems/number-of-longest-increasing-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/number-of-longest-increasing-subsequence/submissions/764152378/)已核对 223/223 个用例。运行时间 7 ms，击败 **100.00%**，内存 19.7 MB，击败 5.06%。 [查看同语言对比](../../官方判题.md)

统计最长严格递增子序列的个数，位置不同的方案分别计算。

## 按长度分层，用末尾值和前缀和计数

用每个长度的最小末尾值二分出当前元素能达到的最长长度。同一层的末尾值按到达顺序不增，存其相反数和累计方案数，在前一层二分找出严格小于当前值的后缀并求和。

## 为什么成立

接到当前元素的最长方案都来自前一层且末尾严格更小。若某次末尾比同层以前的最小末尾更大，它就能接在旧方案后面而进入更长层，所以层内单调性始终成立。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def findNumberOfLIS(self, nums):
        tails = []
        ends = []
        counts = []
        for x in nums:
            i = bisect_left(tails, x)
            ways = 1
            if i:
                row = ends[i - 1]
                j = bisect_right(row, -x)
                ways = counts[i - 1][-1] - counts[i - 1][j]
            if i == len(tails):
                tails.append(x)
                ends.append([])
                counts.append([0])
            else:
                tails[i] = x
            ends[i].append(-x)
            counts[i].append(counts[i][-1] + ways)
        return counts[-1][-1]
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

二分计数时要剔除相等的末尾。不同位置的相同数虽不能互接，却能产生不同的方案。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
