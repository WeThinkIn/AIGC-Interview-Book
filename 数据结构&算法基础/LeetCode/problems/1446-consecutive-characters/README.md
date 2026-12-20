# 1446. 连续字符

[力扣中国站原题](https://leetcode.cn/problems/consecutive-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

返回只含一种字母的最长连续子串长度。

## 维护以当前字母结尾的同字符段长

若当前字母与上一位相同就延长连续段，否则从一重新计数。每步更新最长段。

## 为什么成立

每个满足要求的连续段都有唯一结束位置。以该位置结尾的最大长度由前一位是否相同完全决定。

## Python 3 实现

```python
class Solution:
    def maxPower(self, s):
        best = length = 0
        prev = None
        for c in s:
            length = length + 1 if prev == c else 1
            best = max(best, length)
            prev = c
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最后一段没有后续字符触发切换，逐位更新可避免遗漏。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
