# 2073. 买票需要的时间

[力扣中国站原题](https://leetcode.cn/problems/time-needed-to-buy-tickets/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每人每次买一张票，仍有需求则排到队尾，求指定位置的人完成买票需要多久。

## 按目标最后一次买票之前每个人可排到的轮数计数

设目标需要 t 张票。目标及其前面的人最多轮到 t 次，后面的人在目标完成前最多轮到 t−1 次，各自再受实际需求限制。

## 为什么成立

每一轮尚未完成的人保持原相对顺序。目标在第 t 轮轮到自己时结束计时，前后两个区间的可用轮次数因此只差一，按每人实际买票次数相加就是总秒数。

## Python 3 实现

```python
class Solution:
    def timeRequiredToBuy(self, tickets, k):
        last = tickets[k]
        return sum(min(x, last - (i > k)) for i, x in enumerate(tickets))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

目标只需要一张票时，它后面的人不会在计时结束前买到票。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
