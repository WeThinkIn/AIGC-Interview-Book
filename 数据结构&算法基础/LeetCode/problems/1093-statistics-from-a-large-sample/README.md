# 1093. 大样本统计

[力扣中国站原题](https://leetcode.cn/problems/statistics-from-a-large-sample/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

输入每个样本值的出现频次，返回最小值、最大值、均值、中位数和众数。

## 直接由直方图计算五项统计量

从两端找到非零频次位置，取最高频次的位置作众数。按值累加加权总和与累计频次，定位两个中央下标。

## 为什么成立

有序样本中每个值会占据长度为对应频次的连续段，两个中央下标落入的段决定中位数。加权和除以总数正是样本均值。

## Python 3 实现

```python
class Solution:
    def sampleStats(self, count):
        n = sum(count)
        total = 0
        lo = next(i for i, k in enumerate(count) if k)
        hi = next(i for i in range(len(count) - 1, -1, -1) if count[i])
        mode = max(range(len(count)), key=count.__getitem__)
        a = (n - 1) // 2
        b = n // 2
        seen = 0
        for i, k in enumerate(count):
            total += i * k
            if seen <= a < seen + k:
                first = i
            if seen <= b < seen + k:
                second = i
            seen += k
        return [float(lo), float(hi), total / n, (first + second) / 2, float(mode)]
```

时间为 O(U)，辅助空间为 O(1)。

## 边界与验证

U 为 256 个可能值。样本数量可达十亿，不能展开全部数据。奇数样本的两个中央下标相同。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 概率与统计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
