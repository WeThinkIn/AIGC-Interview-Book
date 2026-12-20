# 164. 最大间距

[力扣中国站原题](https://leetcode.cn/problems/maximum-gap/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/maximum-gap/submissions/764038681/)已核对 46/46 个用例。运行时间 122 ms，击败 **98.48%**，内存 31.2 MB，击败 83.89%。 [查看同语言对比](../../官方判题.md)

在线性时间内计算排序后相邻元素的最大差值。

## 按平均间距向上取整分桶

桶宽取极差除以 n−1 后的向上取整值。每桶只记最小和最大值，依次计算相邻非空桶的首尾差。

## 为什么成立

所有相邻间距之和等于极差，其中最大者至少等于桶宽。整数落在同一桶内的差严格小于桶宽，因此答案必然出现在两个非空桶之间，且桶数最多为 n。

## Python 3 实现

```python
class Solution:
    def maximumGap(self, nums):
        n = len(nums)
        if n < 2:
            return 0
        low, high = min(nums), max(nums)
        if low == high:
            return 0
        width = (high - low + n - 2) // (n - 1)
        size = (high - low) // width + 1
        mins, maxs = [high + 1] * size, [low - 1] * size
        for x in nums:
            i = (x - low) // width
            if x < mins[i]:
                mins[i] = x
            if x > maxs[i]:
                maxs[i] = x
        prev = low
        ans = 0
        for a, b in zip(mins, maxs):
            if a <= b:
                ans = max(ans, a - prev)
                prev = b
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

全相等时直接返回零，避免桶宽为零。跨过空桶时必须保留上一个非空桶的最大值。

本地通过 2 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 桶排序 · 基数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
