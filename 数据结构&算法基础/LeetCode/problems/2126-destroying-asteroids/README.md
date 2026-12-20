# 2126. 摧毁小行星

[力扣中国站原题](https://leetcode.cn/problems/destroying-asteroids/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

行星可以按任意顺序吸收质量不大于自己的小行星，判断能否吸收全部。

## 按质量的二进制位数分桶

按质量的二进制位数分桶，只记录每桶最小值与总质量。从轻到重检查能否吸收该桶最轻的一颗，通过后直接加上整桶质量。

## 为什么成立

同一桶内的最大质量严格小于最小质量的两倍。吸收最轻一颗后自身质量至少达到该桶最小质量的两倍，足以清空该桶。连最轻的一颗也无法吸收时，后面的桶同样不可达。

## Python 3 实现

```python
class Solution:
    def asteroidsDestroyed(self, mass, asteroids):
        minima = [float("inf")] * 18
        sums = [0] * 18
        for x in asteroids:
            b = x.bit_length()
            sums[b] += x
            if x < minima[b]:
                minima[b] = x
        for lo, total in zip(minima, sums):
            if total:
                if mass < lo:
                    return False
                mass += total
        return True
```

时间为 O(n + log U)，U 为最大质量上界，辅助空间为 O(log U)。

## 边界与验证

质量上限为十万，位数最多十七。空桶跳过，质量相等也能吸收。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
