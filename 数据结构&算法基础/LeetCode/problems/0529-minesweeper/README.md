# 529. 扫雷游戏

[力扣中国站原题](https://leetcode.cn/problems/minesweeper/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/minesweeper/submissions/764053926/)已核对 54/54 个用例。运行时间 2 ms，击败 **100.00%**，内存 19.6 MB，击败 79.65%。 [查看同语言对比](../../官方判题.md)

按扫雷游戏的揭示规则更新一次点击后的棋盘。

## 在棋盘上标记已入栈的格子

遇到 M 只更新被点击的格子。其余情况暂时把入栈空格写作 B，检查相邻格后，有数字就写数字，否则继续展开周围尚未揭示的空格。

## 为什么成立

临时标记不改变 M 的位置，因此不会影响相邻计数。只有零邻居计数的空格向外扩展，栈恰好覆盖需揭示的空白区域及其数字边界。

## Python 3 实现

```python
class Solution:
    def updateBoard(self, board, click):
        x, y = click
        if board[x][y] == "M":
            board[x][y] = "X"
            return board
        m, n = len(board), len(board[0])
        todo = [(x, y)]
        board[x][y] = "B"
        while todo:
            i, j = todo.pop()
            count = 0
            around = []
            for u in range(max(0, i - 1), min(m, i + 2)):
                for v in range(max(0, j - 1), min(n, j + 2)):
                    if board[u][v] == "M":
                        count += 1
                    elif board[u][v] == "E":
                        around.append((u, v))
            if count:
                board[i][j] = str(count)
            else:
                for u, v in around:
                    board[u][v] = "B"
                    todo.append((u, v))
        return board
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

行列范围分别裁剪到棋盘内。入栈时就标记能避免同一格被多个邻居重复加入。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
