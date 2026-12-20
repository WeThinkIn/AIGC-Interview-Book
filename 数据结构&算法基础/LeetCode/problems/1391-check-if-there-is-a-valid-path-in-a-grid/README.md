# 1391. 检查网格中是否存在有效路径

[力扣中国站原题](https://leetcode.cn/problems/check-if-there-is-a-valid-path-in-a-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

网格中每个街道单元有两个方向的出口，判断能否从左上角走到右下角。

## 从起点的两个出口分别沿街道走到底

按上右下左编号，尝试从起点的每个出口出发。进入下一格时先核对它有对应的反向开口，若可进入，另一个开口就是唯一的前进方向。

## 为什么成立

合法连接构成的无向图中每点度数至多为二，一个分量只能是路径或环。从入口沿唯一的另一个方向前进，若遇到环就一定会回到起点，因此不必额外标记所有访问过的格子。

## Python 3 实现

```python
class Solution:
    def hasValidPath(self, grid):
        m, n = len(grid), len(grid[0])
        doors = ((), (1, 3), (0, 2), (2, 3), (1, 2), (3, 0), (0, 1))
        dr = (-1, 0, 1, 0)
        dc = (0, 1, 0, -1)
        for first in doors[grid[0][0]]:
            r = c = 0
            direction = first
            while True:
                if r == m - 1 and c == n - 1:
                    return True
                r += dr[direction]
                c += dc[direction]
                if not (0 <= r < m and 0 <= c < n) or (r == 0 and c == 0):
                    break
                x, y = doors[grid[r][c]]
                enter = direction ^ 2
                if x == enter:
                    direction = y
                elif y == enter:
                    direction = x
                else:
                    break
        return False
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

只有一个格子时已经到达终点。相邻并不表示相通，两格的出口必须相对。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
