# 2357. 使数组中所有元素都等于零

[力扣中国站原题](https://leetcode.cn/problems/make-array-zero-by-subtracting-equal-amounts/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每步可以从所有正数中减掉不超过最小正数的同一个正整数，求全部变零的最少操作数。

## 统计不同的正值

把初始数组中的零排除，返回剩下的不同数值个数。

## 为什么成立

每次减法保持所有正数之间的差，最多只能让当前最小的一组同时归零。每次正好减去最小值，就能每步消去一个不同值，达到下界。

## Python 3 实现

```python
class Solution:
    def minimumOperations(self, nums):
        return len(set(nums) - {0})
```

时间为 O(n)，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

初始全零时无需操作。若许多元素相等，可以在同一次操作中一起清零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
