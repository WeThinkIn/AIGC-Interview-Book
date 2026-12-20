# 2348. 全 0 子数组的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-zero-filled-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

求数组中全部元素都为零的非空连续子数组数量。

## 按右端点统计连续零后缀

维护以当前下标为结尾的连续零数量。遇到零就加一并把新长度累加到答案，遇到其他数字则清零。

## 为什么成立

当前零后缀长度为 t 时，从它的任一位置开始到当前下标都是全零子数组，恰好有 t 个。按右端点统计不会遗漏也不会重复。

## Python 3 实现

```python
class Solution:
    def zeroFilledSubarray(self, nums):
        streak = total = 0
        for x in nums:
            if x:
                streak = 0
            else:
                streak += 1
                total += streak
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

负数和正数一样会截断零段，整段为零时答案是连续自然数之和。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
