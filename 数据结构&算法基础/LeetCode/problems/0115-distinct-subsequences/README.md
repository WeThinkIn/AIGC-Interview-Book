# 115. 不同的子序列

[力扣中国站原题](https://leetcode.cn/problems/distinct-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/distinct-subsequences/submissions/764037040/)已核对 66/66 个用例。运行时间 150 ms，击败 **81.41%**，内存 19.2 MB，击败 92.01%。 [查看同语言对比](../../官方判题.md)

统计从源串中按原顺序选出目标串的不同下标方案数。

## 只更新目标中匹配当前字符的位置

为目标串每个字符保存逆序下标列表。源串每读一个字符，就把匹配位置前一格的方案数累加到该位置。

## 为什么成立

原有计数代表跳过当前字符，新增计数代表选中当前字符。两种方案互斥，逆序更新保证一次读入只能使用一次。

## Python 3 实现

```python
class Solution:
    def numDistinct(self, s, t):
        if len(s) < len(t):
            return 0
        positions = {}
        for j in range(len(t), 0, -1):
            positions.setdefault(t[j - 1], []).append(j)
        dp = [1] + [0] * len(t)
        for c in s:
            for j in positions.get(c, ()):
                dp[j] += dp[j - 1]
        return dp[-1]
```

时间为 O(mn) 上界，辅助空间为 O(n)。

## 边界与验证

空目标的方案数为一。m 为源串长度，n 为目标长度，字符种类多时只更新命中位置可减少运算。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
