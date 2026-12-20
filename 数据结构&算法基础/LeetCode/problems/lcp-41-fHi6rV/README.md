# LCP 41. 黑白翻转棋

[力扣中国站原题](https://leetcode.cn/problems/fHi6rV/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

任选一个空位落黑子，连续翻转被黑子夹住的白子，求最多能翻转多少枚。

## 只从新变黑的棋子继续扩展

枚举所有落点。每次从新增的黑子向八个方向扫描，若连续白子的另一端是黑子，就把整段翻为黑色并加入后续处理栈。

## 为什么成立

初始局面没有可翻转的白子。每次新形成的夹击至少有一端是刚变黑的棋子，因此只检查这些新增端点就足够。每枚白子至多变黑一次。

## Python 3 实现

```python
class Solution:
    def flipChess(self, chessboard):
        m, n = len(chessboard), len(chessboard[0])
        dirs = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]

        def place(i, j):
            grid = [list(row) for row in chessboard]
            grid[i][j] = "X"
            stack = [(i, j)]
            count = 0
            while stack:
                x, y = stack.pop()
                for a, b in dirs:
                    u, v = x + a, y + b
                    while 0 <= u < m and 0 <= v < n and grid[u][v] == "O":
                        u += a
                        v += b
                    if 0 <= u < m and 0 <= v < n and grid[u][v] == "X":
                        u -= a
                        v -= b
                        while (u, v) != (x, y):
                            grid[u][v] = "X"
                            stack.append((u, v))
                            count += 1
                            u -= a
                            v -= b
            return count

        return max(
            place(i, j) for i in range(m) for j in range(n) if chessboard[i][j] == "."
        )
```

时间为 O((mn)²·max(m,n))，辅助空间为 O(mn)。

## 边界与验证

落下的新黑子不计入翻转数。各候选落点之间要恢复原始棋局，空格不能跨越。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
