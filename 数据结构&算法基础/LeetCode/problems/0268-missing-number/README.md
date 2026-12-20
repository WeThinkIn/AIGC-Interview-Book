# 268. 丢失的数字

[力扣中国站原题](https://leetcode.cn/problems/missing-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/missing-number/submissions/764043392/)已核对 122/122 个用例。运行时间 2 ms，击败 **72.40%**，内存 20.1 MB，击败 79.52%。 [查看同语言对比](../../官方判题.md)

从零到 n 的互异整数中恰好少一个，找出缺失值。

## 完整等差数列的和减去实有总和

由数组长度得到范围上界，计算完整序列的等差和，再减去数组所有元素之和。

## 为什么成立

每个已出现的数在两项中各贡献一次并相互抵消，仅缺失值出现在完整序列一侧。

## Python 3 实现

```python
class Solution:
    def missingNumber(self, nums):
        n = len(nums)
        return n * (n + 1) // 2 - sum(nums)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

缺少零时差值也为零。该公式依赖元素互异且只缺一个值。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
