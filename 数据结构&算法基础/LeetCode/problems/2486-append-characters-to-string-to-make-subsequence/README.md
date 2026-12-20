# 2486. 追加字符以获得子序列

[力扣中国站原题](https://leetcode.cn/problems/append-characters-to-string-to-make-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

只允许向原串尾部追加字符，求让目标串成为其子序列所需的最少追加数量。

## 贪心匹配目标串的最长前缀

用指针指向目标中下一个待匹配字符，按顺序扫描原串，遇到相同字符就推进。扫描结束后直接追加目标剩余后缀。

## 为什么成立

在原串中越早匹配当前目标字符，留给后面字符的选择就越多，因此得到的匹配前缀最长。追加字符只能排在原串所有位置之后，未匹配部分至少还需逐字追加，直接补后缀即可。

## Python 3 实现

```python
class Solution:
    def appendCharacters(self, s, t):
        i = 0
        for c in s:
            if c == t[i]:
                i += 1
                if i == len(t):
                    return 0
        return len(t) - i
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题面保证目标非空。若已完整匹配，要及时返回零，避免继续访问目标串末尾之外的位置。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
