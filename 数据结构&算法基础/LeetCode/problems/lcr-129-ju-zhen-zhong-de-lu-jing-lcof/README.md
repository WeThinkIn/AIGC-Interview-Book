# LCR 129. 字母迷宫

[力扣中国站原题](https://leetcode.cn/problems/ju-zhen-zhong-de-lu-jing-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在字符矩阵中沿上下左右拼出目标词，同一路径不能重复经过同一个格子。

## 在当前路径内标记访问并回滚

先检查字符总量，缺少任何字符都可直接失败。若末字符更少见就反向搜索。命中当前字符后暂时把该格写成 None，仅在递归返回时恢复原字符。

## 为什么成立

网格的邻接关系是双向的，反转一条合法路径仍然合法。路径标记排除所有已用格，恢复后不影响别的分支。首步最多四个方向，后续至少不能退回上一个格子。L 为词长，d 为不同字符数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def wordPuzzle(self, board, word):
        m, n = len(board), len(board[0])
        if len(word) > m * n:
            return False
        counts = Counter(ch for row in board for ch in row)
        if Counter(word) - counts:
            return False
        if counts[word[0]] > counts[word[-1]]:
            word = word[::-1]

        def search(r, c, k):
            if board[r][c] != word[k]:
                return False
            if k + 1 == len(word):
                return True
            board[r][c] = None
            ok = (
                (r > 0 and search(r - 1, c, k + 1))
                or (r + 1 < m and search(r + 1, c, k + 1))
                or (c > 0 and search(r, c - 1, k + 1))
                or (c + 1 < n and search(r, c + 1, k + 1))
            )
            board[r][c] = word[k]
            return ok

        return any(search(i, j, 0) for i in range(m) for j in range(n))
```

时间为 O(mn·3ᴸ)，辅助空间为 O(L + d)。

## 边界与验证

即使已经找到一条成功路径也要恢复网格。只检查频次不足以证明存在路径，还要验证实际相邻关系。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 回溯 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
