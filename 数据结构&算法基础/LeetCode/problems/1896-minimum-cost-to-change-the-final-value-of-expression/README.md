# 1896. 反转表达式值的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-change-the-final-value-of-expression/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

允许翻转数字或切换与、或运算符，求把表达式结果反转的最少操作次数。

## 用括号栈维护子表达式得到零和一的最小代价

对子表达式记录强制结果为零或一的两种费用。遇到运算符和右操作数，分别尝试保留运算符与花一次修改它，再合并两边费用。括号用栈保存外层现场。

## 为什么成立

与运算要为一必须两边都为一，要为零只需任意一边为零，另一边保留原值即可。或运算反之。比较两种运算符已覆盖所有修改。每个子式有一个费用为零，因此最终较大的费用正好是反转代价。

## Python 3 实现

```python
class Solution:
    def minOperationsToFlip(self, expression):
        stack = []
        left = op = None
        for c in expression:
            if c == "(":
                stack.append((left, op))
                left = op = None
                continue
            if c in "&|":
                op = c
                continue
            if c == ")":
                right = left
                left, op = stack.pop()
            else:
                right = (0, 1) if c == "0" else (1, 0)
            if op is None:
                left = right
            else:
                a, b = left
                x, y = right
                left = (
                    min(min(a, x) + (op == "|"), a + x + (op == "&")),
                    min(b + y + (op == "|"), min(b, y) + (op == "&")),
                )
                op = None
        return max(left)
```

时间为 O(n)，辅助空间为 O(h)，h 为括号最大嵌套深度。

## 边界与验证

与和或同优先级并从左到右执行。括号深度可很大，使用显式栈避免递归限制。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数学 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
