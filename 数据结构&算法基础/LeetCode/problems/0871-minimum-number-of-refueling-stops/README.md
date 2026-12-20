# 871. 最低加油次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-refueling-stops/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给定初始油量和沿途站点，求到达目标所需的最少加油次数。

## 在已能到达的站里选择最多油量

把当前最大可达位置之前的所有未选站点放进大顶堆。必须再加油时，选择其中油量最多的一个，更新可达位置并收集新增站点。

## 为什么成立

油箱没有容量上限，经过站点时是否加油可延后判断。在已有选择固定的条件下，下一次选油量最多的可达站会使新可达位置最远，原本能选的后续站不会因此消失。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def minRefuelStops(self, target, startFuel, stations):
        reach = startFuel
        i = stops = 0
        fuels = []
        while reach < target:
            while i < len(stations) and stations[i][0] <= reach:
                heappush(fuels, -stations[i][1])
                i += 1
            if not fuels:
                return -1
            reach -= heappop(fuels)
            stops += 1
        return stops
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

恰好用尽油量时也能在当前位置加油或抵达终点。堆空且不能到达目标时无解。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
