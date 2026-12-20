# 2516. 每种字符至少取 K 个

[力扣中国站原题](https://leetcode.cn/problems/take-k-of-each-character-from-left-and-right/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次可以从左端或右端取一个字符，求收集到三种字符各至少 k 个的最少次数。

## 留下最长的中间段，保证两端数量充足

把未取的连续子串视为窗口，计数表记录窗口外的字符数。窗口向右扩张后若当前字符在外面的数量不够，就移动左端直到足够。用总长减去最大合法窗口长度。

## 为什么成立

从两端取走的字符恰好是某个连续窗口的补集。每次扩张只可能破坏新字符对应的约束，最早恢复合法的左端保留了最长后缀，因此能找到全局最长保留段。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def takeCharacters(self, s, k):
        outside = Counter(s)
        if any(outside[c] < k for c in "abc"):
            return -1
        left = longest = 0
        for i, c in enumerate(s):
            outside[c] -= 1
            while outside[c] < k:
                outside[s[left]] += 1
                left += 1
            longest = max(longest, i - left + 1)
        return len(s) - longest
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

任一字符总量不足直接无解。k 为零时整个字符串都能留下，答案为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
