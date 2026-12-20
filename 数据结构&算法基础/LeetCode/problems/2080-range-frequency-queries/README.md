# 2080. 区间内查询数字的频率

[力扣中国站原题](https://leetcode.cn/problems/range-frequency-queries/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

对固定数组多次查询某个值在闭区间中的出现次数。

## 倒排每个值的有序出现位置

从左到右扫描数组，按数值收集下标。查询时在对应列表中分别找到首个不小于左端点、首个大于右端点的位置。

## 为什么成立

列表天然升序，符合条件的下标构成连续一段。两次二分确定这段的起点和开右界，位置之差就是出现次数。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right
from collections import defaultdict


class RangeFreqQuery:
    def __init__(self, arr):
        self.where = defaultdict(list)
        for i, x in enumerate(arr):
            self.where[x].append(i)

    def query(self, left, right, value):
        pos = self.where.get(value, ())
        return bisect_right(pos, right) - bisect_left(pos, left)
```

时间为 初始化 O(n)，查询 O(log(f+1))，f 为该值频次，辅助空间为 O(n)。

## 边界与验证

值未出现时对空序列二分返回零。左右端点自身也计入范围。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 线段树 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
