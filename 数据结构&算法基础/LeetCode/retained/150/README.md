# 150. 逆波兰表达式求值

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/150/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 原地复用操作数栈的次栈顶

运算符出现时弹出右操作数，左操作数留在栈顶，计算结束后直接覆盖它。正整数除法先取绝对值再恢复符号，以便负商向零截断。输入有 n 项，时间 O(n)，辅助空间 O(n)。

该 Python 3 版本已通过 3 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def evalRPN(self, tokens):
        a = []
        push = a.append
        pop = a.pop
        for item in tokens:
            if item == "+":
                y = pop()
                a[-1] += y
            elif item == "-":
                y = pop()
                a[-1] -= y
            elif item == "*":
                y = pop()
                a[-1] *= y
            elif item == "/":
                y = pop()
                x = a[-1]
                d = abs(x) // abs(y)
                a[-1] = -d if (x < 0) ^ (y < 0) else d
            else:
                push(int(item))
        return a[-1]
```
