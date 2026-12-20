# 782. 变为棋盘

[力扣中国站原题](https://leetcode.cn/problems/transform-to-chessboard/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

仅允许交换整行或整列，使相邻格颜色都不同，求最少交换次数。

## 用首行首列把棋盘拆成两个交替序列

每行必须等于首行或首行逐位取反的结果。通过此检查后，只需分别计算首行、首列变成交替序列所需的交换次数。

## 为什么成立

行之间相等或互补的关系在交换行列后不变。满足它时，首列决定行类型、首行决定列类型，分别交替就得到棋盘。固定一种起始颜色后，两个方向的错位可以成对交换，每次正好修复两个位置。

## Python 3 实现

```python
class Solution:
    def movesToChessboard(self, board):
        n = len(board)
        first = board[0]
        flipped = [1 - x for x in first]
        for row in board:
            if row != first and row != flipped:
                return -1

        def moves(seq):
            count = sum(seq)
            if abs(n - 2 * count) > 1:
                return -1
            wrong = sum(x != (i & 1) for i, x in enumerate(seq))
            if n & 1:
                return (n - wrong if count > n // 2 else wrong) // 2
            return min(wrong, n - wrong) // 2

        rows = moves([row[0] for row in board])
        cols = moves(first)
        return rows + cols if rows >= 0 and cols >= 0 else -1
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

两种颜色数量差不能超过一。奇数长度只能让出现较多的颜色先出现，偶数长度比较两种起始颜色。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
