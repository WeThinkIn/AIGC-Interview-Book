# 1763. 最长的美好子字符串

[力扣中国站原题](https://leetcode.cn/problems/longest-nice-substring/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

寻找每种出现的字母都同时有大小写的最长子串，等长时取最早的。

## 按缺少另一种大小写的字母递归分段

检查当前段里哪些字母缺少另一种大小写，在这些位置全部切开。递归查找各子段，按原顺序保留最长的结果。

## 为什么成立

缺失的对应字母在任何更短子串里也不会出现，因此合法子串不能跨越切点。若无切点，整段都合法。每层至少去掉一种字母，同层各段互不重叠。

## Python 3 实现

```python
class Solution:
    def longestNiceSubstring(self, s):
        def solve(lo, hi):
            chars = set(s[lo:hi])
            bad = {c for c in chars if c.swapcase() not in chars}
            if not bad:
                return s[lo:hi]
            best = ""
            for i in range(lo, hi):
                if s[i] in bad:
                    part = solve(lo, i)
                    if len(part) > len(best):
                        best = part
                    lo = i + 1
            part = solve(lo, hi)
            return part if len(part) > len(best) else best

        return solve(0, len(s))
```

时间为 O(nΣ)，Σ 为字母种类数，辅助空间为 O(n+Σ²)。

## 边界与验证

等长时保留左边的结果。没有合法非空串时返回空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
