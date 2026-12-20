# 999. 可以被一步捕获的棋子数

[力扣中国站原题](https://leetcode.cn/problems/available-captures-for-rook/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

计算国际象棋棋盘上的白车一步能吃到多少枚黑卒。

## 从棋盘上的车沿四个方向扫描

先定位唯一的白车，再沿水平和竖直四个方向查找第一个非空格，仅在该格是黑卒时计数。

## 为什么成立

白车只能沿行列直线移动，且不能越过任何棋子，因此每个方向至多有一个可达目标。四个方向互不重复。

## Python 3 实现

```python
class Solution:
    def numRookCaptures(self, board):
        i, j = next((i, row.index("R")) for i, row in enumerate(board) if "R" in row)
        total = 0
        for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            x, y = i + dx, j + dy
            while 0 <= x < 8 and 0 <= y < 8:
                c = board[x][y]
                if c != ".":
                    total += c == "p"
                    break
                x += dx
                y += dy
        return total
```

时间为 固定棋盘下 O(1)，辅助空间为 O(1)。

## 边界与验证

白象同样会挡住去路。到达棋盘边界还没遇到棋子时，该方向贡献为零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
