# 299. 猜数字游戏

[力扣中国站原题](https://leetcode.cn/problems/bulls-and-cows/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/bulls-and-cows/submissions/764043813/)已核对 152/152 个用例。运行时间 1 ms，击败 **96.37%**，内存 19.3 MB，击败 15.03%。 [查看同语言对比](../../官方判题.md)

根据秘密数字和猜测，返回位置正确与仅数字正确的数量。

## 由多重集交集扣除同位匹配

逐位统计相等的位置，再按每个数字在两串中出现次数的较小值求总匹配数。总匹配减去位置正确的数量，就是仅数字正确的数量。

## 为什么成立

对任一数字，先配掉位置相等的部分会使两边频数同时减少相同数量。剩余可配数等于原较小频数减去同位匹配数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def getHint(self, secret, guess):
        same = sum(a == b for a, b in zip(secret, guess))
        matched = sum((Counter(secret) & Counter(guess)).values())
        return f"{same}A{matched - same}B"
```

时间为 O(n)，辅助空间为 O(1)，十个数字。

## 边界与验证

同一数字可能出现多次，使用普通集合会低估可匹配的数量。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
