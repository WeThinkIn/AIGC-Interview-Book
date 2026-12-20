# 2414. 最长的字母序连续子字符串的长度

[力扣中国站原题](https://leetcode.cn/problems/length-of-the-longest-alphabetical-continuous-substring/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

返回最长的一段连续子串长度，要求后一个字母在字母表中紧跟前一个字母。

## 跟踪字母编号逐次加一的最长后缀

维护以当前字符结尾的连续长度。如果新字符编码比前一个大一就延长，否则从当前字符重新开始。

## 为什么成立

相邻字符满足连续条件时，可以把上一位置的最长合法后缀整体延伸。条件不满足时，任何跨过该相邻对的子串都不合法，所以最长后缀只有当前一个字符。

## Python 3 实现

```python
class Solution:
    def longestContinuousSubstring(self, s):
        best = run = 1
        for i in range(1, len(s)):
            run = run + 1 if ord(s[i]) == ord(s[i - 1]) + 1 else 1
            if run > best:
                best = run
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

字母 z 后接 a 不算连续。非空字符串至少有一个长度为一的合法子串。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
