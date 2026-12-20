# LCR 138. 有效数字

[力扣中国站原题](https://leetcode.cn/problems/biao-shi-shu-zhi-de-zi-fu-chuan-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断一个字符串在去掉首尾空格后是否为合法整数、小数或科学计数法数字。

## 分别检查尾数和指数中的数字、符号与小数点

扫描时记下是否见过小数点、指数符号，以及当前数字段是否含有数字。正负号只能位于开头或指数符号之后。进入指数时清除已有数字标记。

## 为什么成立

每种特殊字符都在合法位置才能被接受。指数符号出现前要求已有尾数，扫描结束时又必须在当前段中见到数字，所以不会接受缺少尾数或指数的输入。

## Python 3 实现

```python
class Solution:
    def validNumber(self, s):
        s = s.strip(" ")
        seen = dot = exp = False
        for i, ch in enumerate(s):
            if "0" <= ch <= "9":
                seen = True
            elif ch in "+-" and (i == 0 or s[i - 1] in "eE"):
                continue
            elif ch == "." and not dot and not exp:
                dot = True
            elif ch in "eE" and seen and not exp:
                exp, seen = True, False
            else:
                return False
        return seen
```

时间为 O(n)，辅助空间为 O(n) 含去除空格后的字符串。

## 边界与验证

点号本身不构成数字。允许 1. 和 .5，但指数部分只能是整数，内部空格也不合法。

本地通过 3 组公开输入和 83 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
