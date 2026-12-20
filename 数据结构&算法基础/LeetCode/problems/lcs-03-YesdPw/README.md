# LCS 03. 主题空间

[力扣中国站原题](https://leetcode.cn/problems/YesdPw/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCS.md)

求不与内部走廊或地图外侧相邻的最大同色四连通区域面积。

## 给地图补走廊并遍历同色连通块

将地图外围补一圈零，按行展平。每次从未访问的非零格出发，沿同色格扩展并累计面积，遇到零就记录该区域与走廊相邻。

## 为什么成立

补零后内部走廊与外侧走廊可以统一判断。四邻搜索恰好访问整个同色分量，只有所有格子的邻居都没有零时，整块区域才合格。

## Python 3 实现

```python
class Solution:
    def largestArea(self, grid):
        m, n = len(grid), len(grid[0])
        width = n + 2
        border = "0" * width
        cells = list(border + "".join("0" + row + "0" for row in grid) + border)
        directions = (-1, 1, -width, width)
        best = 0
        for start, color in enumerate(cells):
            if color == "0" or color == "#":
                continue
            stack = [start]
            cells[start] = "#"
            area = 0
            closed = True
            while stack:
                x = stack.pop()
                area += 1
                for d in directions:
                    y = x + d
                    if cells[y] == "0":
                        closed = False
                    elif cells[y] == color:
                        cells[y] = "#"
                        stack.append(y)
            if closed and area > best:
                best = area
        return best
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

已访问格使用单独符号。发现走廊后仍要遍历完整个区域，防止把剩余部分当成另一个封闭区域。

本地通过 2 组公开输入和 102 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
