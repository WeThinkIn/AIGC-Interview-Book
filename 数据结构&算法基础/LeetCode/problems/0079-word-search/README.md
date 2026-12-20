# 79. 单词搜索

[中国站原题](https://leetcode.cn/problems/word-search/) · 回溯 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/word-search/submissions/764029421/)已核对 90/90 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 49.19%。 [查看同语言对比](../../官方判题.md)

在字符矩阵中沿上下左右拼出目标词，同一路径不能重复经过同一个格子。

## 在当前路径内标记访问并回滚

先检查字符总量，缺少任何字符都可直接失败。若末字符更少见就反向搜索。命中当前字符后暂时把该格写成 None，仅在递归返回时恢复原字符。

## 为什么成立

网格的邻接关系是双向的，反转一条合法路径仍然合法。路径标记排除所有已用格，恢复后不影响别的分支。首步最多四个方向，后续至少不能退回上一个格子。L 为词长，d 为不同字符数。

## Python 3

```python
from collections import Counter


class Solution:
    def exist(self, board, word):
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

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 括号生成](../0022-generate-parentheses/README.md) · [下一题 · 分割回文串](../0131-palindrome-partitioning/README.md)
