# 1332. 删除回文子序列

[力扣中国站原题](https://leetcode.cn/problems/remove-palindromic-subsequences/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每次删除一个回文子序列，求清空只含 a 和 b 的非空字符串所需的最少次数。

## 用两个同字符子序列给出上界

若整个字符串是回文，一次即可。否则先删所有 a，再删所有 b。

## 为什么成立

一次删完要求原串本身就是回文。非回文时至少两次，而两个同字符子序列都是回文，给出了可行的两步方案。

## Python 3 实现

```python
class Solution:
    def removePalindromeSub(self, s):
        return 1 if s == s[::-1] else 2
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

允许删除不连续的子序列。字符种类超过两种时不能照搬这个结论。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
