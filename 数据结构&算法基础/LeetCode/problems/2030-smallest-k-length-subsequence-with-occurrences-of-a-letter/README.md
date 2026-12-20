# 2030. 含特定字母的最小子序列

[力扣中国站原题](https://leetcode.cn/problems/smallest-k-length-subsequence-with-occurrences-of-a-letter/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

从字符串选长度 k 的子序列，指定字母至少出现给定次数，并使字典序最小。

## 给指定字母保留名额的单调栈

维护还需要的指定字母数量与后缀中的可用数量。遇到较小字符时，只在删除栈顶后仍能补足长度和指定字母时弹栈。插入普通字符前为剩余要求留足空位。

## 为什么成立

更早的较小字符能严格改善字典序。两项可行性检查确保每次移除之后仍存在满足条件的补全方式。若不能移除，保留栈顶或保留该长度的名额就是达成限制的必要条件。

## Python 3 实现

```python
class Solution:
    def smallestSubsequence(self, s, k, letter, repetition):
        stack = []
        left = s.count(letter)
        need = repetition
        for i, c in enumerate(s):
            while stack and stack[-1] > c and len(stack) + len(s) - i > k:
                if stack[-1] == letter and left <= need:
                    break
                need += stack.pop() == letter
            if len(stack) < k:
                if c == letter:
                    stack.append(c)
                    need -= 1
                elif k - len(stack) > need:
                    stack.append(c)
            left -= c == letter
        return "".join(stack)
```

时间为 O(n)，辅助空间为 O(k)。

## 边界与验证

指定字母允许超过最低次数，所需名额可以变成负数。检查能否弹出时后缀仍含当前字符。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 字符串 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
