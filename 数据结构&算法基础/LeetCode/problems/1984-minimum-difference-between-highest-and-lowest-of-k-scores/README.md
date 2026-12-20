# 1984. 学生分数的最小差值

[力扣中国站原题](https://leetcode.cn/problems/minimum-difference-between-highest-and-lowest-of-k-scores/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从学生成绩中选 k 人，使最高分与最低分的差最小。

## 在排序数组中寻找跨度最小的 k 项窗口

排序后逐个考察长度为 k 的连续窗口，取末项与首项之差的最小值。

## 为什么成立

任意选出的 k 项中，若最小项是排序后的第 i 项，最大项至少在第 i+k−1 个位置。取从 i 起的连续 k 项不会扩大差值，因此枚举窗口足够。

## Python 3 实现

```python
class Solution:
    def minimumDifference(self, nums, k):
        a = sorted(nums)
        return min(a[i + k - 1] - a[i] for i in range(len(a) - k + 1))
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

k 等于一时差值为零。重复成绩可分别选择。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
