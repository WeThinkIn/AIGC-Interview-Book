# 1021. 删除最外层的括号

[力扣中国站原题](https://leetcode.cn/problems/remove-outermost-parentheses/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

把有效括号串拆成不可再分的有效段，去掉每段的最外层括号。

## 根据嵌套深度过滤原语外层

读左括号前判断当前深度，读右括号时先降低深度。只在判断时深度非零的情况下保留该字符。

## 为什么成立

每个原语从深度零开始，在第一次回到零时结束。只有开头和末尾的两个括号会在判断时深度为零。

## Python 3 实现

```python
class Solution:
    def removeOuterParentheses(self, s):
        depth = 0
        ans = []
        for c in s:
            if c == ")":
                depth -= 1
            if depth:
                ans.append(c)
            if c == "(":
                depth += 1
        return "".join(ans)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

连续多个空括号对各自构成一个原语，全部被删除。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 括号序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
