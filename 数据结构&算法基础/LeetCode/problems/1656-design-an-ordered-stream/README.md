# 1656. 设计有序流

[力扣中国站原题](https://leetcode.cn/problems/design-an-ordered-stream/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

编号唯一的条目乱序到达，每次插入后返回从当前等待编号起连续可输出的所有值。

## 用单调指针释放新接通的连续区间

按编号直接存储，维护首个尚未输出的位置。每次插入后尽量向右跨过已填位置，返回本轮跨过的切片。

## 为什么成立

指针之前的条目已按序输出，之后的任何空位都不能被越过。填补缺口后释放最长连续段，恰好保证每项只返回一次。

## Python 3 实现

```python
class OrderedStream:
    def __init__(self, n):
        self.data = [None] * (n + 1)
        self.pos = 1

    def insert(self, idKey, value):
        self.data[idKey] = value
        start = self.pos
        while self.pos < len(self.data) and self.data[self.pos] is not None:
            self.pos += 1
        return self.data[start : self.pos]
```

时间为 每次 O(1+r)，r 为本次输出数量，全部调用合计 O(n)，辅助空间为 O(n)。

## 边界与验证

编号从一开始。插入位置仍在等待编号之后时返回空列表。

本地通过 1 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 数据流

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
