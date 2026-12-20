# 1638. 统计只差一个字符的子串数目

[力扣中国站原题](https://leetcode.cn/problems/count-substrings-that-differ-by-one-character/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

统计两个字符串中长度相等、恰好一位不同的子串出现对数。

## 沿对齐对角线记录最近两次失配

按起点差值依次对齐两串，沿每条对角线记录最近和倒数第二个失配位置。每个结束位置贡献这两个位置的差。

## 为什么成立

固定结束位置时，合法起点必须在倒数第二个失配之后，同时不能晚于最后失配，这样区间恰有一次不同。每对子串有唯一对齐方式和结束位置。

## Python 3 实现

```python
class Solution:
    def countSubstrings(self, s, t):
        total = 0
        for offset in range(1 - len(t), len(s)):
            i = max(0, offset)
            j = i - offset
            last = prev = i - 1
            while i < len(s) and j < len(t):
                if s[i] != t[j]:
                    prev, last = last, i
                total += last - prev
                i += 1
                j += 1
        return total
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

没有失配时两个位置都指向起点前一位，贡献零。重叠出现的子串要分别计数。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 动态规划 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
