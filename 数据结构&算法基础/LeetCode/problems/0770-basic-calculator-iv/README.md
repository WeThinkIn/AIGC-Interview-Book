# 770. 基本计算器 IV

[力扣中国站原题](https://leetcode.cn/problems/basic-calculator-iv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

将给定的变量代入多项式，展开括号、合并同类项并按次数和字典序输出。

## 按优先级解析并用有序变量元组表示单项式

分别解析因子、乘积与加减表达式。常数的变量元组为空，变量项按字典序记录全部因子。相加减时更新系数，相乘时合并变量元组并把系数相乘。

## 为什么成立

顺序排序使交换变量顺序得到同一个键，恰好实现同类项合并。解析层级让乘法优先，括号内递归调用整个表达式解析器，所以运算顺序与题意一致。

## Python 3 实现

```python
import re
from collections import defaultdict


class Solution:
    def basicCalculatorIV(self, expression, evalvars, evalints):
        values = dict(zip(evalvars, evalints))
        tokens = re.findall(r"[a-z]+|[0-9]+|[()+*-]", expression)
        i = 0

        def factor():
            nonlocal i
            token = tokens[i]
            i += 1
            if token == "(":
                result = poly()
                i += 1
                return result
            if token.isdigit():
                return {(): int(token)}
            if token in values:
                return {(): values[token]}
            return {(token,): 1}

        def product():
            nonlocal i
            result = factor()
            while i < len(tokens) and tokens[i] == "*":
                i += 1
                term = factor()
                new = defaultdict(int)
                for a, x in result.items():
                    for b, y in term.items():
                        new[tuple(sorted(a + b))] += x * y
                result = {m: c for m, c in new.items() if c}
            return result

        def poly():
            nonlocal i
            result = product()
            while i < len(tokens) and tokens[i] in ("+", "-"):
                sign = 1 if tokens[i] == "+" else -1
                i += 1
                for m, c in product().items():
                    result[m] = result.get(m, 0) + sign * c
                    if not result[m]:
                        del result[m]
            return result

        terms = poly()
        return [
            "*".join((str(terms[m]),) + m)
            for m in sorted(terms, key=lambda m: (-len(m), m))
            if terms[m]
        ]
```

时间为 O(L + P·D log(D+1) + T·D log(T+1))，P 为展开与合并的项对数，D 为最大次数加一，T 为输出项数，辅助空间为 O(L+SD)，S 为同时保留的中间项数。

## 边界与验证

不能省略一或负一的系数。变量重复出现会增加次数，系数归零则不输出该项。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 递归 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
