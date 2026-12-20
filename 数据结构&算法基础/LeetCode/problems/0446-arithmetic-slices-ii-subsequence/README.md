# 446. 等差数列划分 II - 子序列

[力扣中国站原题](https://leetcode.cn/problems/arithmetic-slices-ii-subsequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/arithmetic-slices-ii-subsequence/submissions/764049790/)已核对 101/101 个用例。运行时间 374 ms，击败 **91.94%**，内存 56.2 MB，击败 85.48%。 [查看同语言对比](../../官方判题.md)

统计长度至少为三且公差一致的所有下标子序列。

## 按末下标和公差累计可延长的序列

令每个位置的字典记录以本位结尾、长度至少为二的各公差序列数量。枚举前一个位置，延长对应公差的已有序列，并新增一条二元序列。

## 为什么成立

每条长度至少三的等差子序列都有唯一的最后两个下标。去掉末项后恰好落入前一位置的对应公差状态，因此每条会在延长时计入一次。

## Python 3 实现

```python
class Solution:
    def numberOfArithmeticSlices(self, nums):
        dp = [{} for _ in nums]
        total = 0
        for i, x in enumerate(nums):
            row = dp[i]
            for j in range(i):
                d = x - nums[j]
                extend = dp[j].get(d, 0)
                total += extend
                row[d] = row.get(d, 0) + extend + 1
        return total
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

新形成的二元序列只作后续状态，不能立刻计入总数。零公差与负公差同样有效。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
