# LCR 184. 设计自助结算系统

[力扣中国站原题](https://leetcode.cn/problems/dui-lie-de-zui-da-zhi-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

维护一个先进先出的结算队列，同时支持随时查询所有待结算金额中的最大值。

## 用单调队列保留仍可能成为最大值的金额

普通队列负责结算顺序。另一个双端队列保持金额不增，新金额入队前从尾部移去所有更小金额。结算时若移除的值等于候选队首，就同步移除一次。

## 为什么成立

后入队且金额更大的项目一定比早先较小的项目更晚离开，后者无需再作为最大值候选。每项进入和离开候选队列最多一次。

## Python 3 实现

```python
from collections import deque


class Checkout:
    def __init__(self):
        self.line = deque()
        self.peaks = deque()

    def get_max(self):
        return self.peaks[0] if self.peaks else -1

    def add(self, value):
        while self.peaks and self.peaks[-1] < value:
            self.peaks.pop()
        self.peaks.append(value)
        self.line.append(value)

    def remove(self):
        if not self.line:
            return -1
        value = self.line.popleft()
        if self.peaks[0] == value:
            self.peaks.popleft()
        return value
```

时间为 每次摊还 O(1)，辅助空间为 O(n)。

## 边界与验证

重复最大值要分别保留，入队时只弹出严格更小的金额。队列为空时查询与移除均返回 −1。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 队列 · 单调队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
