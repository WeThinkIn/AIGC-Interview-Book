# 130. 被围绕的区域

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/130/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 按行压入与边界连通的连续区段

从四条边上的 O 向内扩展，把一条连续水平段整体标记为安全区域。只需再处理它上下两行与这段相接的位置。每个格子最多标记一次，每个格子产生常数个邻居检查。时间 O(mn)，辅助空间 O(mn)，原地写回。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def solve(self, board):
        m, n = len(board), len(board[0])
        if min(m, n) < 3:
            return
        todo = [(i, j) for i in (0, m - 1) for j in range(n)]
        todo.extend((i, j) for j in (0, n - 1) for i in range(1, m - 1))
        while todo:
            i, j = todo.pop()
            row = board[i]
            if row[j] != "O":
                continue
            while j > 0 and row[j - 1] == "O":
                j -= 1
            while j < n and row[j] == "O":
                row[j] = "#"
                if i and board[i - 1][j] == "O":
                    todo.append((i - 1, j))
                if i + 1 < m and board[i + 1][j] == "O":
                    todo.append((i + 1, j))
                j += 1
        for row in board:
            row[:] = ["O" if v == "#" else "X" for v in row]
```
