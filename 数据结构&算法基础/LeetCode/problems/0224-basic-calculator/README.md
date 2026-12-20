# 224. 基本计算器

[力扣中国站原题](https://leetcode.cn/problems/basic-calculator/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/basic-calculator/submissions/764042801/)已核对 49/49 个用例。运行时间 34 ms，击败 **96.53%**，内存 19.8 MB，击败 96.08%。 [查看同语言对比](../../官方判题.md)

计算只含整数、加减、空格和括号的有效算式，支持一元负号。

## 栈中保存括号外的累计符号

把括号外的符号乘进内部每一项。进入括号就把当前符号压栈，遇到加减时先结算上一个数，再由栈顶决定下一项的实际符号。

## 为什么成立

只含加减的算式展开后，每个数的系数等于各层符号的乘积。栈顶记录当前层的外部乘积，扫描该层加减号即可确定每个系数。

## Python 3 实现

```python
class Solution:
    def calculate(self, s):
        total = value = 0
        sign = 1
        outer = [1]
        for ch in s:
            if ch.isdigit():
                value = value * 10 + ord(ch) - 48
            elif ch in "+-":
                total += sign * value
                value = 0
                sign = outer[-1] if ch == "+" else -outer[-1]
            elif ch == "(":
                outer.append(sign)
            elif ch == ")":
                total += sign * value
                value = 0
                outer.pop()
        return total + sign * value
```

时间为 O(n)，辅助空间为 O(d)，d 为括号嵌套深度。

## 边界与验证

遇右括号要结清末项并清空数字。首位的负号和括号前的负号都可由初始值零统一处理。

本地通过 3 组公开输入和 104 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 递归 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
