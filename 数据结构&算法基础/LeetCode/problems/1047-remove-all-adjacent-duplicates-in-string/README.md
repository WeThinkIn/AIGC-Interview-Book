# 1047. 删除字符串中的所有相邻重复项

[力扣中国站原题](https://leetcode.cn/problems/remove-all-adjacent-duplicates-in-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

不断删除相邻相同的两个字符，直到无法继续，返回最终字符串。

## 用栈维护已消除相邻重复项的前缀

扫描时将当前字符与栈顶比较。相同则弹出栈顶，不同则压入新字符。

## 为什么成立

处理前缀已经没有相邻重复项，追加字符只能在末尾形成新的一对。删除该对后剩余部分仍是先前化简好的前缀。

## Python 3 实现

```python
class Solution:
    def removeDuplicates(self, s):
        stack = []
        for c in s:
            if stack and stack[-1] == c:
                stack.pop()
            else:
                stack.append(c)
        return "".join(stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

一次删除可能让后续字符与更早的字符匹配，栈会保留这些尚未抵消的字符。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
