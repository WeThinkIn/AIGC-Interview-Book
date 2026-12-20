# 1960. 两个回文子字符串长度的最大乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-of-the-length-of-two-palindromic-substrings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

选两个互不相交的奇数长度回文子串，最大化它们长度的乘积。

## 用 Manacher 半径还原每个切点两侧的最长奇回文

线性求出每个中心的最大奇回文半径，在对应左右端点登记长度。向内传播长度减二的候选，再分别计算前缀和后缀能容纳的最大回文长度。

## 为什么成立

同一中心的所有较短奇回文都可由最长回文反复去掉两端得到，因此端点传播不会漏掉可用的短回文。两个不相交子串之间一定存在切点，两边各取最长便是该切点的最佳乘积。

## Python 3 实现

```python
class Solution:
    def maxProduct(self, s):
        n = len(s)
        radius = [0] * n
        prefix = [1] * n
        suffix = [1] * n
        l, r = 0, -1
        for i in range(n):
            d = 1 if i > r else min(radius[l + r - i], r - i + 1)
            while i >= d and i + d < n and s[i - d] == s[i + d]:
                d += 1
            radius[i] = d
            a, b = i - d + 1, i + d - 1
            if b > r:
                l, r = a, b
            prefix[b] = max(prefix[b], 2 * d - 1)
            suffix[a] = max(suffix[a], 2 * d - 1)
        for i in range(n - 2, -1, -1):
            prefix[i] = max(prefix[i], prefix[i + 1] - 2)
        for i in range(1, n):
            suffix[i] = max(suffix[i], suffix[i - 1] - 2)
            prefix[i] = max(prefix[i], prefix[i - 1])
        for i in range(n - 2, -1, -1):
            suffix[i] = max(suffix[i], suffix[i + 1])
        return max(prefix[i] * suffix[i + 1] for i in range(n - 1))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

只计算奇数长度。单个字符也是回文，切点两侧都要非空。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · Manacher 算法 · 哈希函数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
