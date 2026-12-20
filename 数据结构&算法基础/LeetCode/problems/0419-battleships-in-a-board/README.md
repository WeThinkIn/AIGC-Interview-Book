# 419. 棋盘上的战舰

[力扣中国站原题](https://leetcode.cn/problems/battleships-in-a-board/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/battleships-in-a-board/submissions/764159910/)已核对 27/27 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.6 MB，击败 94.23%。 [查看同语言对比](../../官方判题.md)

棋盘上的标记组成互不正交相邻的水平或竖直连续段，求段数。

## 只计数每段的左端或上端

扫描标记格，只在其上方和左方都没有同类标记时增加计数。

## 为什么成立

横向段只有最左格没有左邻标记，纵向段只有最上格没有上邻标记。不同段不会上下左右相接，因此每段恰有一个格子入选。

## Python 3 实现

```python
class Solution:
    def countBattleships(self, board):
        return sum(
            cell == "X"
            and (i == 0 or board[i - 1][j] == ".")
            and (j == 0 or row[j - 1] == ".")
            for i, row in enumerate(board)
            for j, cell in enumerate(row)
        )
```

时间为 O(mn)，辅助空间为 O(1)。

## 对照实现 · 保存左侧状态和上一行，直接识别舰首

逐行扫描时维护左边一个格子的值，并用上一行的引用查看正上方。当前有船且这两处都没有船时增加一次。

合法战舰为横向或纵向连续段，不同战舰不会上下左右相接。每一艘恰有一个格子的左侧与上方都为空。

时间为 O(mn)，辅助空间为 O(1)。新的一行须重置左侧状态，第一行不查上方。整个扫描不修改棋盘。

```python
class Solution:
    def countBattleships(self, board):
        ans = 0
        prev = None
        for row in board:
            last = "."
            for j, c in enumerate(row):
                if c == "X" and last == "." and (prev is None or prev[j] == "."):
                    ans += 1
                last = c
            prev = row
        return ans
```

## 边界与验证

首行和首列缺失的邻居当作空位。对角相邻不影响计数，扫描不改写棋盘。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
