# 794. 有效的井字游戏

[力扣中国站原题](https://leetcode.cn/problems/valid-tic-tac-toe-state/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

判断一个三乘三井字棋盘是否可能由双方轮流落子并在获胜时停止得到。

## 联立落子数量与先后手获胜条件

枚举三行、三列和两条对角线。先检查先手比后手多零或一枚，再核对获胜者是否为最后落子的人。

## 为什么成立

双方专属的胜利条件要求不同的落子数差，所以同时获胜必被排除。三乘三棋盘单方最多五子，两条获胜线只能交于一个可作为最后一手的位置，不可能存在三个互不相容的胜利条件。去掉最后获胜的一子后无连线，余子交替放置即可。

## Python 3 实现

```python
class Solution:
    def validTicTacToe(self, board):
        lines = list(board) + ["".join(t) for t in zip(*board)]
        lines.extend(
            (
                "".join(board[i][i] for i in range(3)),
                "".join(board[i][2 - i] for i in range(3)),
            )
        )
        s = "".join(board)
        diff = s.count("X") - s.count("O")
        if diff not in (0, 1):
            return False
        if "XXX" in lines and diff != 1:
            return False
        if "OOO" in lines and diff != 0:
            return False
        return True
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

未分胜负不要求棋盘填满，空格需要参与位置判断。

本地通过 3 组公开输入和 165 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
