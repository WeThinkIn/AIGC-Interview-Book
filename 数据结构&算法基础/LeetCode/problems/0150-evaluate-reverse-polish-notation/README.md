# 150. 逆波兰表达式求值

[力扣中国站原题](https://leetcode.cn/problems/evaluate-reverse-polish-notation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/evaluate-reverse-polish-notation/submissions/764038424/)已核对 24/24 个用例。运行时间 2 ms，击败 **71.91%**，内存 20.3 MB，击败 79.20%。 [查看同语言对比](../../官方判题.md)

计算有效逆波兰表达式，除法结果向零截断。

## 用操作数栈计算后缀表达式

遇到数字就入栈，遇到运算符就取出两个最近的完整子表达式结果。先弹出的数位于右侧，计算后再将新值入栈。

## 为什么成立

后缀表达式先给出两个操作数再给出运算符，故栈顶两项恰好构成当前运算的两个输入。

## Python 3 实现

```python
class Solution:
    def evalRPN(self, tokens):
        stack = []
        for x in tokens:
            if x not in {"+", "-", "*", "/"}:
                stack.append(int(x))
                continue
            b = stack.pop()
            a = stack.pop()
            if x == "+":
                v = a + b
            elif x == "-":
                v = a - b
            elif x == "*":
                v = a * b
            else:
                v = abs(a) // abs(b)
                if (a < 0) != (b < 0):
                    v = -v
            stack.append(v)
        return stack[0]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

负数直接使用整除会向下取整。先取绝对值整除再恢复符号，可严格实现向零截断。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
