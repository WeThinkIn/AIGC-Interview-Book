# 1784. 检查二进制字符串字段

[力扣中国站原题](https://leetcode.cn/problems/check-if-binary-string-has-at-most-one-segment-of-ones/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断以一开头的二进制串中，所有的一是否只组成一段。

## 排除零后面再次出现一的情况

检查串里有没有相邻字符零和一按此顺序出现。

## 为什么成立

首个字符保证已经开始一段一。以后若出现从零回到一的跳变，就会开始第二段。反之所有的一都在开头连续出现。

## Python 3 实现

```python
class Solution:
    def checkOnesSegment(self, s):
        return "01" not in s
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全是一的字符串也只有一段。判断依赖于题给的首字符条件。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
