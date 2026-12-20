# 1106. 解析布尔表达式

[力扣中国站原题](https://leetcode.cn/problems/parsing-a-boolean-expression/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

求由布尔常量、非、与、或及多层括号组成的合法表达式真值。

## 遇到右括号就规约最近的逻辑运算

运算符和布尔值进栈，忽略逗号与左括号。遇到右括号时弹出一组值，分别记录是否含真、是否含假，再按其前的运算符求值并压回。

## 为什么成立

每个嵌套子表达式在右括号到达时都已经规约成单个真值。最近的运算符正好隔开当前一组参数和外层参数。

## Python 3 实现

```python
class Solution:
    def parseBoolExpr(self, expression):
        stack = []
        for c in expression:
            if c in "(,":
                continue
            if c != ")":
                stack.append(c)
                continue
            yes = no = False
            while stack[-1] in "tf":
                v = stack.pop()
                if v == "t":
                    yes = True
                else:
                    no = True
            op = stack.pop()
            result = not yes if op == "!" else yes if op == "|" else not no
            stack.append("t" if result else "f")
        return stack[0] == "t"
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

非只有一个参数。显式栈可以应对数千层嵌套，纯常量表达式也能直接读出答案。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 递归 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
