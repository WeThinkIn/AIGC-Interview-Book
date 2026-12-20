# 2598. 执行操作后的最大 MEX

[力扣中国站原题](https://leetcode.cn/problems/smallest-missing-non-negative-integer-after-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每个数可以反复加减固定步长，求最终能达到的最大最小缺失非负整数。

## 按余数寻找最先耗尽的一类

按步长统计余数。每类从最小非负代表开始，依次填入同余数，首个无法填入的数等于余数加上该类数量乘步长。

## 为什么成立

加减步长不会改变余数，同余类内部却可以互相转换。各类独立填满前缀后，最小的缺口就是整体上界且能够达到。数量最小的类先耗尽，平局取小余数。

## Python 3 实现

```python
class Solution:
    def findSmallestInteger(self, nums, value):
        counts = [0] * value
        for x in nums:
            counts[x % value] += 1
        r = min(range(value), key=counts.__getitem__)
        return r + value * counts[r]
```

时间为 O(n+v)，v 为操作步长，辅助空间为 O(v)。

## 边界与验证

Python 对正步长取模能把负数归入正确的非负余数类。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
