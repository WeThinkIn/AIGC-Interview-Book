# 51. N 皇后

[中国站原题](https://leetcode.cn/problems/n-queens/) · 回溯 · 困难 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/n-queens/submissions/764029527/)已核对 9/9 个用例。运行时间 2 ms，击败 **99.96%**，内存 19.1 MB，击败 99.82%。 [查看同语言对比](../../官方判题.md)

在 n×n 棋盘上放 n 个皇后，要求互不同列、同行或对角线，列出全部棋盘。

## 用列和两类对角线的位集合筛选

一行只放一枚皇后，用列掩码和两组对角线掩码计算这一行可放的位置。反复取可用集合的最低位，进入下一行时把两类斜线威胁分别左移和右移。

## 为什么成立

进入某一行时，三个掩码恰好描述前面所有皇后能攻击的列。只选择补集中的位置就不会冲突，每个合法棋盘又唯一对应一串行选择。Z 为解数，复杂度按题目小规模位运算计算。

## Python 3

```python
class Solution:
    def solveNQueens(self, n):
        mask = (1 << n) - 1
        rows = ["." * i + "Q" + "." * (n - 1 - i) for i in range(n)]
        path, result = [], []

        def visit(columns, left_diag, right_diag):
            if columns == mask:
                result.append(path.copy())
                return
            available = mask & ~(columns | left_diag | right_diag)
            while available:
                bit = available & -available
                available ^= bit
                path.append(rows[bit.bit_length() - 1])
                visit(columns | bit, (left_diag | bit) << 1, (right_diag | bit) >> 1)
                path.pop()

        visit(0, 0, 0)
        return result
```

时间为 O(n! + n²Z) 上界，辅助空间为 O(n²) 不含输出。

## 边界与验证

Python 的按位取反有无限符号扩展，必须与 n 位有效掩码相与。行字符串可以预先构造并在多个解之间共享。

本地已核对 2 组公开输入和 9 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 分割回文串](../0131-palindrome-partitioning/README.md) · [下一题 · 搜索插入位置](../0035-search-insert-position/README.md)
