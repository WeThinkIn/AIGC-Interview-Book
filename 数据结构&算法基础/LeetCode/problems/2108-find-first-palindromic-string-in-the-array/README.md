# 2108. 找出数组中的第一个回文字符串

[力扣中国站原题](https://leetcode.cn/problems/find-first-palindromic-string-in-the-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

返回数组中的第一个回文词。

## 按原顺序比较单词与其逆序

顺序检查每个单词和它的反向副本是否一致，找到第一个匹配项即返回。

## 为什么成立

回文的定义正是与逆序相同，按原顺序首次命中的单词之前没有其他回文词。

## Python 3 实现

```python
class Solution:
    def firstPalindrome(self, words):
        return next((s for s in words if s == s[::-1]), "")
```

时间为 O(L)，L 为检查过的总字符数，辅助空间为 O(w)，w 为最长单词长度。

## 边界与验证

没有回文词时返回空串，单字母词天然是回文。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
