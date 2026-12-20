# 1396. 设计地铁系统

[力扣中国站原题](https://leetcode.cn/problems/design-underground-system/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

记录乘客进出站事件，查询指定出发站到终点站的历史平均用时。

## 按有向站点对维护总时长和次数

以乘客编号保存尚未结束的进站信息。出站后立即删除记录，把时长和次数加到对应有向站点对。

## 为什么成立

每段完整行程只在出站时结算一次。将同一路线已完成的总时间除以次数，等于逐一保存历史记录后求平均。

## Python 3 实现

```python
from collections import defaultdict


class UndergroundSystem:
    def __init__(self):
        self.inbound = {}
        self.stats = defaultdict(lambda: [0, 0])

    def checkIn(self, id, stationName, t):
        self.inbound[id] = (stationName, t)

    def checkOut(self, id, stationName, t):
        station, start = self.inbound.pop(id)
        data = self.stats[station, stationName]
        data[0] += t - start
        data[1] += 1

    def getAverageTime(self, startStation, endStation):
        total, count = self.stats[startStation, endStation]
        return total / count
```

时间为 各操作期望 O(1)，辅助空间为 O(p+r)，p 为在途乘客数，r 为已完成路线数。

## 边界与验证

往返方向应分开统计。乘客再次进站可复用编号，在途行程不能影响平均值。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
