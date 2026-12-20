# 1801. 积压订单中的订单总数

[力扣中国站原题](https://leetcode.cn/problems/number-of-orders-in-the-backlog/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

依次接收批量买卖订单，按价格规则成交后求未成交订单总数。

## 用买卖两个堆撮合整批订单

卖单按价格升序存放，买单以负价格入堆。每次新单只与对方堆顶撮合，一次扣除可成交的整批数量，把未匹配部分加入己方。

## 为什么成立

堆顶总是规则要求的最优对手价。若它都不能匹配，其他订单同样不行。每次撮合至少消耗完一批，因此所有撮合的总次数与订单批数同阶。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def getNumberOfBacklogOrders(self, orders):
        buy, sell = [], []
        for p, num, side in orders:
            other = sell if side == 0 else buy
            limit = p if side == 0 else -p
            while num and other and other[0][0] <= limit:
                item = other[0]
                if item[1] > num:
                    item[1] -= num
                    num = 0
                else:
                    num -= heappop(other)[1]
            if num:
                heappush(buy if side == 0 else sell, [-limit, num])
        return (sum(x[1] for x in buy) + sum(x[1] for x in sell)) % 1000000007
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

同价可以成交。部分成交只会减少堆顶数量，不影响最优价格，计数最后再取模。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
