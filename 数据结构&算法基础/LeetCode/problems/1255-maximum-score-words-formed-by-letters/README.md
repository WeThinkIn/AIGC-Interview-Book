# 1255. 得分最高的单词集合

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-words-formed-by-letters/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

使用给定字母牌拼出部分单词，每张牌最多使用一次，求能获得的最大分数。

## 按词回溯并用剩余总分剪枝

先去除单独也拼不出的词，预计算剩余词的需求和分值。按分值递减枚举取舍，优先选择能拼出的词，回退时还原字母数量。

## 为什么成立

所有合法词集都有对应的逐词选择序列。剩余词分数总和即使忽略牌数限制也只是收益上界，无法改善答案的分支可直接结束。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maxScoreWords(self, words, letters, score):
        available = Counter(letters)
        items = []
        for w in words:
            cost = Counter(w)
            if not cost - available:
                items.append((sum(score[ord(c) - 97] for c in w), list(cost.items())))
        items.sort(reverse=True)
        remain = [0] * (len(items) + 1)
        for i in range(len(items) - 1, -1, -1):
            remain[i] = remain[i + 1] + items[i][0]
        best = 0

        def visit(i, total):
            nonlocal best
            if total + remain[i] <= best:
                return
            if i == len(items):
                best = total
                return
            value, need = items[i]
            if all(available[c] >= k for c, k in need):
                for c, k in need:
                    available[c] -= k
                visit(i + 1, total + value)
                for c, k in need:
                    available[c] += k
            visit(i + 1, total)

        visit(0, 0)
        return best
```

时间为 最坏 O(S+n log n+2ⁿΣ)，辅助空间为 O(nΣ)。

## 边界与验证

S 是总字符数，Σ 是字母表大小。分值非负，空集得零分，重复单词按不同位置分别决策。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
