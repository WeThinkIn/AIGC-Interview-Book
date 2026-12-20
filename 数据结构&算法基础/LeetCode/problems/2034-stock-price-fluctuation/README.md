# 2034. 股票价格波动

[力扣中国站原题](https://leetcode.cn/problems/stock-price-fluctuation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

价格记录可以乱序到达并更正，支持查询最新时间的价格及全部有效记录的最高价与最低价。

## 用时间戳映射校正两个价格堆的过期记录

时间戳到价格的映射保存最后一次更正，另存最大时间戳。所有更新都压入两个堆，查询最高或最低时不断移除和当前映射不一致的堆顶。

## 为什么成立

每个时间戳的有效价格都在堆里。丢弃不再匹配的项后，首个匹配堆顶就是当前价格中的极值。每条过期记录在每个堆中至多弹出一次。

## Python 3 实现

```python
from heapq import heappush, heappop


class StockPrice:
    def __init__(self):
        self.prices = {}
        self.high = []
        self.low = []
        self.last = 0

    def update(self, timestamp, price):
        self.prices[timestamp] = price
        self.last = max(self.last, timestamp)
        heappush(self.high, (-price, timestamp))
        heappush(self.low, (price, timestamp))

    def current(self):
        return self.prices[self.last]

    def maximum(self):
        while -self.high[0][0] != self.prices[self.high[0][1]]:
            heappop(self.high)
        return -self.high[0][0]

    def minimum(self):
        while self.low[0][0] != self.prices[self.low[0][1]]:
            heappop(self.low)
        return self.low[0][0]
```

时间为 更新 O(log q)，查询当前值 O(1)，极值查询均摊 O(log q)，辅助空间为 O(q)，q 为操作数。

## 边界与验证

最新价格由最大的时间戳决定。反复更正同一时刻的值后，旧值偶然再次相等也不会影响极值结果。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 数据流 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
