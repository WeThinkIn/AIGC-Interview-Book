# 522. 最长特殊序列 II

[力扣中国站原题](https://leetcode.cn/problems/longest-uncommon-subsequence-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/longest-uncommon-subsequence-ii/submissions/764053585/)已核对 102/102 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 97.87%。 [查看同语言对比](../../官方判题.md)

在多个字符串中找仅属于一个字符串的最长子序列。

## 按长度降序检查唯一整串

统计整串频次并按长度从大到小检查。仅出现一次的字符串，只需检查它是否是某个更长串的子序列。匹配时共享一个向前移动的迭代器。

## 为什么成立

若某个子序列只属于一串，包含它的这一整串也不可能是别串的子序列。因此最大解可从完整字符串中选，首个符合条件的候选已经最长。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findLUSlength(self, strs):
        counts = Counter(strs)
        ordered = sorted(counts, key=len, reverse=True)
        for i, s in enumerate(ordered):
            if counts[s] != 1:
                continue
            for j in range(i):
                t = ordered[j]
                if len(t) == len(s):
                    return len(s)
                remaining = iter(t)
                if all(c in remaining for c in s):
                    break
            else:
                return len(s)
        return -1
```

时间为 O(m²L)，m 为串数，L 为最大串长，辅助空间为 O(m)。

## 边界与验证

重复整串不能作为答案，但仍然能排除更短候选。互不相同的等长串不会包含对方。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
