# LCP 76. 魔法棋盘

[力扣中国站原题](https://leetcode.cn/problems/1ybDKD/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

把每个未知格设为空、黑或红，使同一行或列中隔一枚棋子的两枚棋子颜色相同，统计合法棋盘数。

## 每行每列只记最近两枚棋子

沿较长方向逐行扫描。每列和当前行各保存最近两枚非空棋子的颜色，从空序列到两个颜色共有七种状态。若再放一枚棋子，它必须与倒数第二枚同色。空格无需更新颜色。

## 为什么成立

新填一格只会产生以它为最后一枚的三棋子约束，而且只涉及当前行和列。检查两组末尾记录就能判断合法性。记录相同的部分棋盘后续选择一致，因此可以合并计数。

## Python 3 实现

```python
class Solution:
    def getSchemeCount(self, n, m, chessboard):
        if n < m:
            chessboard = list(zip(*chessboard))
            n, m = m, n
        # 状态依次为 空、B、R、BB、BR、RB、RR。
        next_state = ((1, 3, 5, 3, 5, -1, -1), (2, 4, 6, -1, -1, 4, 6))
        dp = {0: 1}
        row_shift = 3 * m
        col_mask = (1 << row_shift) - 1
        for row in chessboard:
            for j, ch in enumerate(row):
                shift = 3 * j
                reset = col_mask ^ (7 << shift)
                nxt = {}
                colors = (
                    (0, 1)
                    if ch == "?"
                    else (0,)
                    if ch == "B"
                    else (1,)
                    if ch == "R"
                    else ()
                )
                for state, ways in dp.items():
                    col = state >> shift & 7
                    cur = state >> row_shift
                    if ch in ".?":
                        updated = state & col_mask if j == m - 1 else state
                        nxt[updated] = nxt.get(updated, 0) + ways
                    for color in colors:
                        trans = next_state[color]
                        x, y = trans[cur], trans[col]
                        if min(x, y) < 0:
                            continue
                        updated = (state & reset) | y << shift
                        if j + 1 < m:
                            updated |= x << row_shift
                        nxt[updated] = nxt.get(updated, 0) + ways
                dp = nxt
        return sum(dp.values())
```

时间为 O(nm·7ᵐ⁺¹) 上界，m 取较短边，辅助空间为 O(7ᵐ⁺¹) 上界。

## 边界与验证

完成一行后只清空当前行的历史，列记录要继续保留。固定空格不能当作打断棋子序列的分隔符。

本地通过 2 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
