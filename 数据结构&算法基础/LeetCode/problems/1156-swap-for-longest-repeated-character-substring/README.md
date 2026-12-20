# 1156. 单字符重复子串的最大长度

[力扣中国站原题](https://leetcode.cn/problems/swap-for-longest-repeated-character-substring/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

最多交换两个位置的字符一次，求能得到的最长单一字符连续段。

## 检查单个连续段和只隔一个字符的同类段

统计每个字符的总次数，然后扫描等字符连续段。当前段可向外扩一格，若前一个不同字符段长度为一，还能与更前面的同类段合并。

## 为什么成立

一次交换最多修复目标区间中的一个异类字符，所以最优区间只涉及一个原有段，或两个只隔一格的同类段。额外可增加的那一格受全串该字符总数限制。

## Python 3 实现

```python
from collections import Counter
from itertools import groupby


class Solution:
    def maxRepOpt1(self, text):
        freq = Counter(text)
        runs = groupby(text)
        last = None
        prev = None
        best = 0
        for ch, it in runs:
            size = sum(1 for _ in it)
            total = size
            if prev and prev[1] == 1 and last and last[0] == ch:
                total += last[1]
            best = max(best, min(freq[ch], total + 1))
            last, prev = prev, (ch, size)
        return best
```

时间为 O(n)，辅助空间为 O(σ)。

## 边界与验证

合并后若别处没有同类字符，可以用其中一端交换掉空隙，长度为两段之和。σ 为不同字符数。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
