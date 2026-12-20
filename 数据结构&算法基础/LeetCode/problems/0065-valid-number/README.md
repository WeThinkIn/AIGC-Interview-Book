# 65. 有效数字

[力扣中国站原题](https://leetcode.cn/problems/valid-number/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/valid-number/submissions/764041233/)已核对 1501/1501 个用例。运行时间 1 ms，击败 **51.94%**，内存 18.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

按给定语法识别可选正负号、小数部分和科学计数法指数。

## 指数出现后重新要求至少一位数字

保存当前部分是否读到数字、是否已有点号以及是否进入指数段。正负号只能在开头或指数标记后出现。读到指数标记时，先验证前半部分，再清空数字标记。

## 为什么成立

尾数至少含一位数字且至多一个小数点。指数只能出现一次且其后必须是整数。各个条件都在扫描当下或字符串结束时检查，因此接受的字符串正好满足语法。

## Python 3 实现

```python
class Solution:
    def isNumber(self, s: str) -> bool:
        digit = dot = exponent = False
        for i, ch in enumerate(s):
            if "0" <= ch <= "9":
                digit = True
            elif ch in "+-":
                if i and s[i - 1] not in "eE":
                    return False
            elif ch == ".":
                if exponent or dot:
                    return False
                dot = True
            elif ch in "eE":
                if exponent or not digit:
                    return False
                exponent = True
                digit = False
            else:
                return False
        return digit
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 按十进制语法整串匹配

把有效数字拆成可选符号、尾数和可选指数。尾数分成有整数部分与省略整数部分两支，后者的小数部分至少有一位。

两支用首字符是数字还是小数点来区分。若有指数，符号后必须跟一到多位数字。整串匹配要求全部字符都能由这些规则解释。

时间为 O(n)，辅助空间为 O(1)。允许 4. 和 .9，单独的小数点、空指数和带小数的指数都不允许。

```python
import re


class Solution:
    def isNumber(self, s):
        return (
            re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s
            )
            is not None
        )
```

## 边界与验证

4. 与 −.9 都合法，孤立的小数点、1e+ 和 2e3.5 都应拒绝。

本地通过 3 组公开输入和 4680 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
