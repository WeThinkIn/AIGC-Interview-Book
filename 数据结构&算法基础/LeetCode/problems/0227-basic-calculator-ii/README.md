# 227. 基本计算器 II

[力扣中国站原题](https://leetcode.cn/problems/basic-calculator-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/basic-calculator-ii/submissions/764042905/)已核对 111/111 个用例。运行时间 49 ms，击败 **85.57%**，内存 20.6 MB，击败 92.72%。 [查看同语言对比](../../官方判题.md)

计算由非负整数和加减乘除组成的有效算式，除法向零截断。

## 保留最后一项处理乘除优先级

保存已经结束的加法项总和与还可能继续乘除的带符号项。读完数字后，按它前面的运算符更新这两部分。

## 为什么成立

乘除只影响当前项，遇加减才表示此前一项完整。把每个乘除链按从左到右的次序计算并加总，等价于按运算优先级求值。

## Python 3 实现

```python
class Solution:
    def calculate(self, s):
        total = term = num = 0
        op = "+"
        for i, ch in enumerate(s):
            if ch.isdigit():
                num = num * 10 + ord(ch) - 48
            if ch in "+-*/" or i == len(s) - 1:
                if op == "+":
                    total += term
                    term = num
                elif op == "-":
                    total += term
                    term = -num
                elif op == "*":
                    term *= num
                else:
                    term = term // num if term >= 0 else -((-term) // num)
                op = ch
                num = 0
        return total + term
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

负数直接整除会向下取整，需要先按绝对值整除再恢复符号。末尾带空格时也要结算最后的数字。

本地通过 3 组公开输入和 104 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
