# 695. 岛屿的最大面积

[力扣中国站原题](https://leetcode.cn/problems/max-area-of-island/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/max-area-of-island/submissions/764153733/)已核对 728/728 个用例。运行时间 14 ms，击败 **86.54%**，内存 19.2 MB，击败 93.25%。 [查看同语言对比](../../官方判题.md)

按水平和竖直相邻关系求网格中面积最大的岛屿。

## 发现陆地时清零并累计每个分量的面积

遇到未访问的陆地就开始一次深度优先遍历，所有入栈位置立即清零。从栈中取出一个格子时面积加一。

## 为什么成立

一次搜索完整覆盖当前起点可达的所有陆地。清零防止重复进入，累计值就是对应连通分量的格子数。

## Python 3 实现

```python
class Solution:
    def maxAreaOfIsland(self, grid):
        h, w = len(grid), len(grid[0])
        best = 0
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if not v:
                    continue
                row[j] = 0
                area = 0
                stack = [(i, j)]
                while stack:
                    r, c = stack.pop()
                    area += 1
                    for x, y in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= x < h and 0 <= y < w and grid[x][y]:
                            grid[x][y] = 0
                            stack.append((x, y))
                if area > best:
                    best = area
        return best
```

时间为 O(mn)，辅助空间为 O(mn) 上界。

## 边界与验证

无陆地时结果为零。会改写输入，不能把斜对角的陆地连入同一岛屿。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
