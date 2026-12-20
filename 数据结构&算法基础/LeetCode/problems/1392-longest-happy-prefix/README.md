# 1392. 最长快乐前缀

[力扣中国站原题](https://leetcode.cn/problems/longest-happy-prefix/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

找出既是前缀又是后缀、但不能等于整个字符串的最长字符串。

## KMP 前缀函数找最长真边界

依次求每个前缀的最长相等真前后缀长度。失配时退回当前匹配段的次长边界，匹配时延长一位。

## 为什么成立

所有更短的可行边界都是当前边界本身的边界。沿前缀函数回退从长到短检查它们，首次延伸成功即得到最长长度。

## Python 3 实现

```python
class Solution:
    def longestPrefix(self, s):
        p = [0] * len(s)
        j = 0
        for i in range(1, len(s)):
            while j and s[i] != s[j]:
                j = p[j - 1]
            if s[i] == s[j]:
                j += 1
            p[i] = j
        return s[:j]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

允许前缀和后缀重叠。没有非空答案时长度为零，返回空串。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 字符串匹配 · 哈希函数 · 滚动哈希

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
