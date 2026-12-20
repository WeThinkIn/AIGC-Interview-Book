# 407. 接雨水 II

[力扣中国站原题](https://leetcode.cn/problems/trapping-rain-water-ii/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/trapping-rain-water-ii/submissions/764159717/)已核对 42/42 个用例。运行时间 71 ms，击败 **98.71%**，内存 23.7 MB，击败 7.33%。 [查看同语言对比](../../官方判题.md)

求二维高度图在雨后能留住的总水量。

## 从最低边界向内扩展水位

把四周格子加入最小堆。每次取出当前最低的有效边界，邻格若低于它就计入高度差，再按地面与边界中的较高者加入堆。

## 为什么成立

格子的水位由通往边界的所有路径中，路径最高点的最小值决定。最小堆首先展开最低出口，其他未处理出口无法给相邻格提供更低的水位。

## Python 3 实现

```python
from heapq import heapify, heappush, heappop


class Solution:
    def trapRainWater(self, heightMap):
        m, n = len(heightMap), len(heightMap[0])
        if min(m, n) < 3:
            return 0
        seen = [bytearray(n) for _ in range(m)]
        heap = []
        for i in range(m):
            for j in range(n) if i == 0 or i == m - 1 else (0, n - 1):
                heap.append((heightMap[i][j], i, j))
                seen[i][j] = 1
        heapify(heap)
        total = 0
        while heap:
            level, i, j = heappop(heap)
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                    seen[x][y] = 1
                    ground = heightMap[x][y]
                    if ground < level:
                        total += level - ground
                    heappush(heap, (max(level, ground), x, y))
        return total
```

时间为 O(mn log(mn))，辅助空间为 O(mn)。

## 对照实现 · 在当前水位下整片扩展低洼区

以边界作为初始最小堆。取出最低水位后，用普通队列扩展所有不高于当前水位的相邻格子，只有遇到更高地形才放回堆。

当前堆顶是通向边界的最低可用水位。所有沿不高于它的格子连通的位置都可按此水位流出，也无法通过更低的边界先被访问，因此能整片结算。

时间为 O(mn log(mn))，辅助空间为 O(mn)。只在四个方向扩展。行数或列数不足三时没有内部区域可以蓄水。

```python
from heapq import heappop, heappush, heapify


class Solution:
    def trapRainWater(self, heightMap):
        m, n = len(heightMap), len(heightMap[0])
        if min(m, n) < 3:
            return 0
        seen = [bytearray(n) for _ in heightMap]
        q = []
        for i, row in enumerate(heightMap):
            for j in range(n) if i in (0, m - 1) else (0, n - 1):
                seen[i][j] = 1
                q.append((row[j], i, j))
        heapify(q)
        total = 0
        while q:
            level, i, j = heappop(q)
            flood = [(i, j)]
            for a, b in flood:
                for x, y in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                    if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                        seen[x][y] = 1
                        h = heightMap[x][y]
                        if h <= level:
                            total += level - h
                            flood.append((x, y))
                        else:
                            heappush(q, (h, x, y))
        return total
```

## 边界与验证

每格入堆时标记，避免重复累加。没有内部格子的地图不会积水。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
