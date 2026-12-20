# 2102. 序列顺序查询

[力扣中国站原题](https://leetcode.cn/problems/sequentially-ordinal-rank-tracker/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

动态增加有评分的景点，第 i 次查询要返回目前排名第 i 的景点，分数相同按名字升序。

## 按已查询次数切分排名的两个堆

前堆保存已经查询次数对应的前 k 名，堆顶是其中最差的一项。后堆保存余下项，堆顶是其中最好的一项。插入有必要时替换前堆堆顶，查询时从后堆移一项到前堆。

## 为什么成立

两个堆的分界始终保持前面 k 项优于后面所有项。新增景点若进入前 k 名只会挤掉其中最后一项，故替换一次即可恢复。查询时后堆首项恰是当前第 k+1 名。

## Python 3 实现

```python
from heapq import heappush, heappop, heapreplace


class _Rank:
    def __init__(self, name, score):
        self.key = (-score, name)

    def __lt__(self, other):
        return self.key > other.key


class SORTracker:
    def __init__(self):
        self.front = []
        self.rest = []

    def add(self, name, score):
        item = _Rank(name, score)
        if self.front and item.key < self.front[0].key:
            item = heapreplace(self.front, item)
        heappush(self.rest, item.key)

    def get(self):
        score, name = heappop(self.rest)
        heappush(self.front, _Rank(name, -score))
        return name
```

时间为 单次操作 O(log(n+1))，辅助空间为 O(n)。

## 边界与验证

排名变化可能使同一个名字多次成为查询结果。前堆反转整个排序键，包含同分时的字典序。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数据流 · 有序集合 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
