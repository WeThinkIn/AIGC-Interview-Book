# 1642. 可以到达的最远建筑

[力扣中国站原题](https://leetcode.cn/problems/furthest-building-you-can-reach/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

上升时可消耗等量砖块或一架梯子，求最多能到达哪栋楼。

## 将梯子保留给已走过的最大几次上升

把所有正高度差暂时分给梯子。用小根堆保留最大的 L 个差值，数量超限时把最小差值改由砖块支付。

## 为什么成立

若梯子用于较小高度差，而较大高度差用砖块，交换后砖块消耗不会增加。因此堆对应当前前缀所需的最少砖块，砖块不足就无法到达下一栋。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def furthestBuilding(self, heights, bricks, ladders):
        q = []
        for i in range(len(heights) - 1):
            gap = heights[i + 1] - heights[i]
            if gap <= 0:
                continue
            heappush(q, gap)
            if len(q) > ladders:
                bricks -= heappop(q)
            if bricks < 0:
                return i
        return len(heights) - 1
```

时间为 O(n log(L+2))，L 为梯子数，辅助空间为 O(L+1)。

## 边界与验证

平地或下降不需要资源。第一次出现负余额时返回当前楼号。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
