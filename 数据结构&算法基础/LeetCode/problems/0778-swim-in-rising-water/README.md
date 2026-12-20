# 778. 水位上升的泳池中游泳

[力扣中国站原题](https://leetcode.cn/problems/swim-in-rising-water/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

水位不断上升，求从左上角连到右下角所需的最低水位。

## 从可达区域选最低的边界格

用小顶堆保存已探索区域外的一圈相邻格子。每次把最低格并入连通区域，更新到目前为止跨过的最大高度。

## 为什么成立

若下一格的高度超过当前水位，所有离开当前区域的路径都至少要达到这个高度；若不超过则不用抬高水位。终点首次并入时，同时得到可行路线和必要下界。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def swimInWater(self, grid):
        n = len(grid)
        seen = {(0, 0)}
        frontier = [(grid[0][0], 0, 0)]
        water = 0
        while frontier:
            height, i, j = heappop(frontier)
            water = max(water, height)
            if i == j == n - 1:
                return water
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < n and 0 <= y < n and (x, y) not in seen:
                    seen.add((x, y))
                    heappush(frontier, (grid[x][y], x, y))
```

时间为 O(n² log(n+1))，辅助空间为 O(n²)。

## 边界与验证

格子入堆优先级只和自身高度有关，所以首次入堆即可标记。起点的高度也必须计入。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 极小化极大

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
