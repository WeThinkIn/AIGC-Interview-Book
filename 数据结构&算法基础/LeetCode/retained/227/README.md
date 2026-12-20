# 227. 基本计算器 II

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/227/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把高优先级运算合并到有符号项

用分词器取出数字与运算符，遇到乘除立即修改上一项，遇到加减则压入新的带符号项。这样最后只需对各项求和。除法用绝对值整除后恢复符号，保证向零截断。按题目的整数范围计，时间和辅助空间均为 O(n)。

该 Python 3 版本已通过 3 组公开样例和 104 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
import re


class Solution:
    def calculate(self, s):
        terms = []
        op = "+"
        for token in re.findall(r"[0-9]+|[-+*/]", s):
            if token in ("+", "-", "*", "/"):
                op = token
                continue
            value = int(token)
            if op == "+":
                terms.append(value)
            elif op == "-":
                terms.append(-value)
            elif op == "*":
                terms[-1] *= value
            else:
                x = terms[-1]
                terms[-1] = x // value if x >= 0 else -((-x) // value)
        return sum(terms)
```
