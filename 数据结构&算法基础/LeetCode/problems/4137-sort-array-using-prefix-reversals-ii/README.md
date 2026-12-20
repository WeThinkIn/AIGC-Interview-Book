# 4137. 通过反转前缀对数组排序 II

[力扣中国站原题](https://leetcode.cn/problems/sort-array-using-prefix-reversals-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

给定允许反转的前缀长度及各自代价。将排列变为升序，求最小总代价，无法排序时返回 −1。

## 用排列作顶点求最小代价

长度至多为 8，直接把排列编码成 bytes。把一次前缀反转看成有权边，用最小堆按当前代价扩展。最长可翻转前缀之后的部分永远不变，可以先排除不可能的情况。

## 为什么成立

所有边权为正，取出当前距离最小且未过期的状态时，该距离已经最小。目标首次这样出堆就可以返回。V 为可达排列数，E 为枚举的转移数。构造邻接状态要复制 O(n) 个字节。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def sortArray(self, nums: list[int], pre: list[int], cost: list[int]) -> int:
        goal = bytes(range(len(nums)))
        start = bytes(nums)
        moves = [(p, c) for p, c in zip(pre, cost) if p > 1]
        fixed = max(pre)
        if start[fixed:] != goal[fixed:]:
            return -1
        distance = {start: 0}
        queue = [(0, start)]
        while queue:
            total, state = heappop(queue)
            if total != distance[state]:
                continue
            if state == goal:
                return total
            for p, price in moves:
                child = state[p - 1 :: -1] + state[p:]
                updated = total + price
                if updated < distance.get(child, 10**18):
                    distance[child] = updated
                    heappush(queue, (updated, child))
        return -1
```

时间为 O(E(n + log(E+1)) + 1)，辅助空间为 O(n(V + E))。

## 边界与验证

最少反转次数对应的方案可能很贵。已经升序时即便只允许长度为 1 的反转，也应返回 0。

本地通过 3 组公开输入和 295 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
