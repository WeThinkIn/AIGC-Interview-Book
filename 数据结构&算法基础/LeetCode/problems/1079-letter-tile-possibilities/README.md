# 1079. 活字印刷

[力扣中国站原题](https://leetcode.cn/problems/letter-tile-possibilities/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

用给定字母牌组成任意长度的非空序列，每张牌最多用一次，求不同序列数。

## 按字母种类插入相同字符

按字母类别处理。对已经有的每种长度 j 的序列，选用 k 个新字母，在最终 j+k 个位置中选择 k 个插入。

## 为什么成立

同一类字母不可区分。对最终结果删掉新字母，可以唯一还原旧序列及插入位置集合，因此组合计数不重不漏。

## Python 3 实现

```python
from collections import Counter
from math import comb


class Solution:
    def numTilePossibilities(self, tiles):
        dp = [1]
        for total in Counter(tiles).values():
            nxt = [0] * (len(dp) + total)
            for n, cnt in enumerate(dp):
                for k in range(total + 1):
                    nxt[n + k] += cnt * comb(n + k, k)
            dp = nxt
        return sum(dp) - 1
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

初始只有空序列。每种字母可以一张也不用，最后从总数中扣除空序列一次。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 回溯 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
