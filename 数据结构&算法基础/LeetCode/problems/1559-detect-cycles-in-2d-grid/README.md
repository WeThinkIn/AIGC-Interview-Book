# 1559. 二维网格图中探测环

[力扣中国站原题](https://leetcode.cn/problems/detect-cycles-in-2d-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

判断网格中能否只经过相同字符、按四邻方向走出长度至少为四的环。

## 同色无向图中检测非父边

从每个未访问格出发搜索同色区域。记录发现每个格子的父格，除父格外若再遇到已访问的同色邻点就发现了环。

## 为什么成立

搜索树中两端已有唯一路径，一条额外边使它们构成环。四邻方格图按坐标和奇偶二分，不存在三角形，排除沿原边返回后环长至少为四。

## Python 3 实现

```python
class Solution:
    def containsCycle(self, grid):
        m, n = len(grid), len(grid[0])
        seen = [bytearray(n) for _ in range(m)]
        for i in range(m):
            for j in range(n):
                if seen[i][j]:
                    continue
                seen[i][j] = 1
                stack = [(i, j, -1, -1)]
                while stack:
                    x, y, p, q = stack.pop()
                    for u, v in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                        if (u == p and v == q) or not (0 <= u < m and 0 <= v < n):
                            continue
                        if grid[u][v] != grid[x][y]:
                            continue
                        if seen[u][v]:
                            return True
                        seen[u][v] = 1
                        stack.append((u, v, x, y))
        return False
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

不能把返回父格当作环。入栈时立即标记，避免同一格重复加入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
