# 354. 俄罗斯套娃信封问题

[力扣中国站原题](https://leetcode.cn/problems/russian-doll-envelopes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/russian-doll-envelopes/submissions/764045690/)已核对 87/87 个用例。运行时间 122 ms，击败 **87.37%**，内存 54 MB，击败 33.43%。 [查看同语言对比](../../官方判题.md)

信封宽和高都严格更大时才能套在外面，求最长嵌套链。

## 同宽逆序后求高度的严格递增子序列

按宽度升序、相同宽度的高度降序排列。再维护每种链长的最小末尾高度，用二分定位高度应替换的位置。

## 为什么成立

宽度递增的合法链会成为高度递增的子序列。同宽组的高度非递增，所以严格递增子序列至多取其中一个，反向也能构成合法链。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def maxEnvelopes(self, envelopes):
        envelopes.sort(key=lambda p: (p[0], -p[1]))
        tails = []
        for w, h in envelopes:
            i = bisect_left(tails, h)
            if i == len(tails):
                tails.append(h)
            else:
                tails[i] = h
        return len(tails)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

对高度相等的情况用左侧插入点替换，以免把相等元素误算作增长。排序会修改输入顺序。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
