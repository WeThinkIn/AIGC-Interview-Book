# 1705. 吃苹果的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-eaten-apples/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每天至多吃一个新鲜苹果，已知各天长出的数量与保鲜时间，求最多能吃多少个。

## 优先吃最早腐烂的苹果并批量处理尾段

按首次腐烂的日期维护批次小根堆。每天加入新批次、清理过期项并取最早到期的一批。没有新苹果后，按批次直接跳过能吃的天数。

## 为什么成立

如果某个方案今天吃了较晚到期的苹果，可以用手上最早到期的替换它。若最早到期的原本日后才吃，交换后较晚到期者仍然新鲜，数量不减。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def eatenApples(self, apples, days):
        q = []
        eaten = 0
        for i, (count, life) in enumerate(zip(apples, days)):
            if count:
                heappush(q, [i + life, count])
            while q and q[0][0] <= i:
                heappop(q)
            if q:
                eaten += 1
                q[0][1] -= 1
                if not q[0][1]:
                    heappop(q)
        day = len(apples)
        while q:
            expires, count = heappop(q)
            if expires > day:
                take = min(count, expires - day)
                day += take
                eaten += take
        return eaten
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

到腐烂当天已不能吃。修改堆顶剩余数量时到期日不变，同一天到期的批次之间次序无关。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
