# 2223. 构造字符串的总得分和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-scores-of-built-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每次在字符串左边添加字符，求构造过程中各个字符串与最终串的最长公共前缀长度之和。

## 用 Z 函数求全部后缀的公共前缀长度

构造过程产生的恰好是全部非空后缀。维护目前右端最远且等于前缀的一段，利用段内偏移处的 Z 值初始化当前匹配长度，再逐字符延长。

## 为什么成立

匹配段内的内容和同长前缀相同，所以已有 Z 值在右端界限以内可直接复用。任何成功的新比较都推进最远右端，失败比较每个起点至多一次，总时间线性。

## Python 3 实现

```python
class Solution:
    def sumScores(self, s):
        n = len(s)
        z = [0] * n
        l = r = 0
        total = n
        for i in range(1, n):
            j = min(r - i, z[i - l]) if i < r else 0
            while i + j < n and s[j] == s[i + j]:
                j += 1
            z[i] = j
            total += j
            if i + j > r:
                l, r = i, i + j
        return total
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

完整字符串与自己匹配的长度为 n，单独计入。右端使用半开区间避免多算一位。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 二分查找 · 字符串匹配 · 后缀数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
