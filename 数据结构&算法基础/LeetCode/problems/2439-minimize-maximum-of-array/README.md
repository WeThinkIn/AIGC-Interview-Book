# 2439. 最小化数组中的最大值

[力扣中国站原题](https://leetcode.cn/problems/minimize-maximum-of-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每次可以把某个非首位置的一单位移给左邻居，求最终数组最大值的最小可能值。

## 取全部前缀平均值向上取整后的最大值

按顺序维护前缀和，每个前缀的总和除以长度向上取整，所有这些结果里的最大值就是答案。

## 为什么成立

只能向左移，任意前缀的总和都不可能下降，因此最大值至少为该前缀的原平均值上取整。以全部下界的最大值为容量，顺序处理每个位置时，前面剩余的总容量一定容得下它的超额部分，逐格左移即可实现。

## Python 3 实现

```python
class Solution:
    def minimizeArrayValue(self, nums):
        s = best = 0
        for i, x in enumerate(nums, 1):
            s += x
            bound = (s + i - 1) // i
            if bound > best:
                best = bound
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第一个元素不能向更左移动，它本身也是第一个前缀给出的下界。使用整数运算避免浮点误差。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
