# 940. 不同的子序列 II

[力扣中国站原题](https://leetcode.cn/problems/distinct-subsequences-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计字符串的不同非空子序列数量，相同内容只计一次。

## 扣掉同一末字符产生的重复子序列

令总数包含空串。遇到字符 c 时，旧子序列可以不变，也可以追加 c。减去上一次追加 c 时产生的数目，再保存本轮追加前的总数。

## 为什么成立

以前已有且以 c 结尾的所有子序列，都能把最后一个 c 换成上次出现的位置，这一集合恰等于上次追加 c 得到的集合。

## Python 3 实现

```python
class Solution:
    def distinctSubseqII(self, s):
        mod = 10**9 + 7
        total = 1
        prev = {}
        for c in s:
            old = total
            total = (2 * total - prev.get(c, 0)) % mod
            prev[c] = old
        return (total - 1) % mod
```

时间为 O(n)，辅助空间为 O(Σ)。

## 边界与验证

Σ 为字母表大小。空串只在最后扣掉一次，做减法后也要取模。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
