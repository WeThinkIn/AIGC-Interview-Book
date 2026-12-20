# 1759. 统计同质子字符串的数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-homogenous-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求所有字符都相同的非空子串数量。

## 按连续等字符段统计所有区间

把相邻相同字符聚成一段，对长度为 L 的段累加 L(L+1)/2。

## 为什么成立

每个合法子串都只能属于一个极大等字符段。该段中长度为一到 L 的子串数依次为 L 到一，相加即三角数。

## Python 3 实现

```python
from itertools import groupby


class Solution:
    def countHomogenous(self, s):
        ans = 0
        for _, g in groupby(s):
            n = sum(1 for _ in g)
            ans += n * (n + 1) // 2
        return ans % 1000000007
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

同一字母在不同段出现时分别统计，结果按题意取模。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
