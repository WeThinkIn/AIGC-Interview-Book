# 594. 最长和谐子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-harmonious-subsequence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/longest-harmonious-subsequence/submissions/764149015/)已核对 208/208 个用例。运行时间 19 ms，击败 **92.48%**，内存 20.8 MB，击败 10.28%。 [查看同语言对比](../../官方判题.md)

求最大值与最小值之差恰好为一的最长子序列。

## 把相邻整数的频次合并

先记每个整数的出现次数，枚举较小值 x，只在 x+1 也出现时把两项的次数相加。

## 为什么成立

差为一的整数集合只能包含一对相邻数，并且两者都要出现。按原数组顺序保留这两种数的所有位置，就能取得该对的最大长度。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findLHS(self, nums):
        counts = Counter(nums)
        return max(
            (size + counts[x + 1] for x, size in counts.items() if x + 1 in counts),
            default=0,
        )
```

时间为 O(n) 期望，辅助空间为 O(d)，d 为不同整数个数。

## 边界与验证

只有一个不同数或各数都不相邻时，返回零。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
