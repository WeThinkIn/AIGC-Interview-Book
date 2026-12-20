# 1825. 求出 MK 平均值

[力扣中国站原题](https://leetcode.cn/problems/finding-mk-average/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

维护最近 m 个数，去掉最小和最大的各 k 个数后，返回中段平均数向下取整的结果。

## 用两棵树状数组维护滑动窗口的截尾平均数

队列负责移除过早的元素。树状数组分别维护每个值的频次和总和，用二进制提升求出前 r 小元素的和。前 m−k 小之和减去前 k 小之和就是中段。

## 为什么成立

按频次向右定位时只跳过累计数量仍小于 r 的整块，同步加上这些块的和。余下元素都等于临界值，只取需要的份数，因此有重复值也能准确切分。

## Python 3 实现

```python
from collections import deque


class MKAverage:
    def __init__(self, m, k):
        self.m = m
        self.k = k
        self.q = deque()
        self.limit = 100000
        self.freq = [0] * (self.limit + 1)
        self.sums = [0] * (self.limit + 1)
        self.cache = None

    def _change(self, x, inc):
        i = x
        val = x * inc
        while i <= self.limit:
            self.freq[i] += inc
            self.sums[i] += val
            i += i & -i

    def addElement(self, num):
        self.q.append(num)
        self._change(num, 1)
        if len(self.q) > self.m:
            self._change(self.q.popleft(), -1)
        self.cache = None

    def _first(self, k):
        i = s = 0
        step = 1 << (self.limit.bit_length() - 1)
        while step:
            j = i + step
            if j <= self.limit and self.freq[j] < k:
                i = j
                k -= self.freq[j]
                s += self.sums[j]
            step >>= 1
        return s + (i + 1) * k

    def calculateMKAverage(self):
        if len(self.q) < self.m:
            return -1
        if self.cache is None:
            self.cache = (self._first(self.m - self.k) - self._first(self.k)) // (
                self.m - 2 * self.k
            )
        return self.cache
```

时间为 初始化 O(U)，更新和首次查询 O(log U)，重复查询 O(1)，辅助空间为 O(U+m)，U=100000。

## 边界与验证

窗口未满返回负一。新增元素后要使缓存失效，重复查询可直接复用结果。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 队列 · 数据流 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
