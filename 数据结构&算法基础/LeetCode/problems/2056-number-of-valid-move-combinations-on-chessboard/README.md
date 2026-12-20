# 2056. 棋盘上有效移动组合的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-valid-move-combinations-on-chessboard/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

各棋子同时选定方向和终点，停下后保持原位，求任何整数时刻都不会同格的选择数。

## 用时刻与棋格组成的位集排除同时占位

为每种合法移动列出第一个到第七个时刻所在格。把每秒六十四格编码成独立的一段位集，停下后重复标记终点。依次选择棋子方案，用按位与排除冲突。

## 为什么成立

棋子最多移动七步，此后所有位置都固定。两个方案位集有交当且仅当某秒结束时处在同一格，逐个合并全部已选状态就能确保没有任意一对冲突。

## Python 3 实现

```python
class Solution:
    def countCombinations(self, pieces, positions):
        lines = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        diags = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        choices = []
        for piece, (i, j) in zip(pieces, positions):
            moves = []
            for dx, dy in [(0, 0)] + (
                lines
                if piece == "rook"
                else diags
                if piece == "bishop"
                else lines + diags
            ):
                path = 0
                for t in range(1, 8):
                    x, y = i + t * dx, j + t * dy
                    if not 1 <= x <= 8 or not 1 <= y <= 8:
                        break
                    bit = 1 << ((t - 1) * 64 + (x - 1) * 8 + y - 1)
                    path |= bit
                    hold = path
                    for _ in range(t + 1, 8):
                        bit <<= 64
                        hold |= bit
                    moves.append(hold)
                    if dx == dy == 0:
                        break
            choices.append(moves)
        choices.sort(key=len)

        def count(i, used):
            if i + 1 == len(choices):
                return sum(not used & m for m in choices[i])
            return sum(count(i + 1, used | m) for m in choices[i] if not used & m)

        return count(0, 0)
```

时间为 O(M^n)，M 为单子最多移动方案数，棋盘固定，辅助空间为 O(nM)，位集长度固定为 448。

## 边界与验证

不移动只计一次。两个棋子在一步内交换位置没有同时落在同一格，允许保留。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 回溯 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
