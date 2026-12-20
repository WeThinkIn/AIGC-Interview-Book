# 1905. 统计子岛屿

[力扣中国站原题](https://leetcode.cn/problems/count-sub-islands/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计第二张二进制网格中完全包含于第一张图某个岛屿内的岛屿数。

## 遍历第二张图的岛屿并检查逐格包含

从第二张网格每个未访问的陆地出发，用栈遍历四邻连通块，同时检查第一张网格同位置是否全部为陆地。

## 为什么成立

第二张图内的连接路径只经过该块的格子。如果所有对应格在第一张图也都是陆地，这些路径仍然存在，因此它们必然属于同一个岛屿。

## Python 3 实现

```python
class Solution:
    def countSubIslands(self, grid1, grid2):
        m, n = len(grid2), len(grid2[0])
        ans = 0
        for i in range(m):
            for j in range(n):
                if not grid2[i][j]:
                    continue
                stack = [(i, j)]
                grid2[i][j] = 0
                ok = 1
                while stack:
                    x, y = stack.pop()
                    ok &= grid1[x][y]
                    for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if 0 <= a < m and 0 <= b < n and grid2[a][b]:
                            grid2[a][b] = 0
                            stack.append((a, b))
                ans += ok
        return ans
```

时间为 O(mn)，辅助空间为 O(mn) 最坏，复用第二张图标记访问。

## 边界与验证

发现不包含的陆地后仍要遍历整块，避免剩余部分重复计数。访问标记会改变第二张网格。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
