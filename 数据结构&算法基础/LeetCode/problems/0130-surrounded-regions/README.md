# 130. 被围绕的区域

[力扣中国站原题](https://leetcode.cn/problems/surrounded-regions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/surrounded-regions/submissions/764037715/)已核对 59/59 个用例。运行时间 3 ms，击败 **86.70%**，内存 21.9 MB，击败 83.21%。 [查看同语言对比](../../官方判题.md)

原地将被 X 包围的 O 区域填成 X，保留与边界相连的 O。

## 从边界反向标记连通区域

从四条边上的 O 出发，沿四邻格搜索，把到达的格子临时写成 #。最后只将标记格恢复为 O，其余全部置为 X。

## 为什么成立

一个区域能逃到边界，当且仅当从边界也能沿同一路径反向到达该区域。因此被标记的格子正好是需要保留的部分。

## Python 3 实现

```python
class Solution:
    def solve(self, board):
        m, n = len(board), len(board[0])
        stack = []

        def mark(i, j):
            if board[i][j] == "O":
                board[i][j] = "#"
                stack.append((i, j))

        for i in range(m):
            mark(i, 0)
            mark(i, n - 1)
        for j in range(n):
            mark(0, j)
            mark(m - 1, j)
        while stack:
            i, j = stack.pop()
            if i:
                mark(i - 1, j)
            if i + 1 < m:
                mark(i + 1, j)
            if j:
                mark(i, j - 1)
            if j + 1 < n:
                mark(i, j + 1)
        for row in board:
            for j, x in enumerate(row):
                row[j] = "O" if x == "#" else "X"
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

入栈时就做标记。单行或单列时同一格可能在初始化阶段被多次检查。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
