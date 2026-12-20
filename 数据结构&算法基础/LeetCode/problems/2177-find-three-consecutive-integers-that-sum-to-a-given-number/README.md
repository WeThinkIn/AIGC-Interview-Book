# 2177. 找到和为给定整数的三个连续整数

[力扣中国站原题](https://leetcode.cn/problems/find-three-consecutive-integers-that-sum-to-a-given-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

给定一个整数，把它写成三个连续整数的和，无解时返回空数组。

## 用三数的平均值确定中项

用目标数除以三。余数为零时以商为中间值，依次返回它的前一个数、自身和后一个数。

## 为什么成立

连续三个整数的和等于中间值的三倍，因此整除是必要条件。按商构造出的三项连续且和正确，也说明条件充分。

## Python 3 实现

```python
class Solution:
    def sumOfThree(self, num):
        mid, rem = divmod(num, 3)
        return [] if rem else [mid - 1, mid, mid + 1]
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

目标为零时可返回负一、零和一，构造出的整数不受非负限制。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
