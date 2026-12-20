# 592. 分数加减运算

[力扣中国站原题](https://leetcode.cn/problems/fraction-addition-and-subtraction/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/fraction-addition-and-subtraction/submissions/764161978/)已核对 105/105 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 85.00%。 [查看同语言对比](../../官方判题.md)

计算分数加减式并输出最简分数。

## 通分后逐项约分

取出每一项带符号的分子与正分母，和累计结果交叉相乘后相加，再除以最大公因数。

## 为什么成立

若当前结果为 a/b，加入 c/d 等于 (ad+bc)/(bd)。同时除以最大公因数保持分值不变且恢复最简形式，所以每轮都代表原表达式已处理的前缀。

## Python 3 实现

```python
import re
from math import gcd


class Solution:
    def fractionAddition(self, expression):
        a, b = 0, 1
        for top, bottom in re.findall(r"([+-]?[0-9]+)/([0-9]+)", expression):
            c, d = int(top), int(bottom)
            a, b = a * d + c * b, b * d
            g = gcd(a, b)
            a //= g
            b //= g
        return f"{a}/{b}"
```

时间为 O(L + k log D)，k 为项数，D 为中间数值规模，辅助空间为 O(L)，L 为表达式长度。

## 对照实现 · 使用分母一到十的最小公倍数统一通分

先把减号转换为加上负数，把表达式分成若干带符号的分数。全部分母都整除 2520，将各项的分子放大到统一分母后相加，最后只约分一次。

2520 是一到十的最小公倍数。通分没有改变任一分数的值，整数求和精确无误，最后除以总分子与分母的最大公约数得到最简结果。

时间为 O(n)，辅助空间为 O(n)，用于拆分算式。开头为负号时跳过拆出的空项。总和为零时约分得到零分之一。

```python
from math import gcd


class Solution:
    def fractionAddition(self, expression):
        total = 0
        for term in expression.replace("-", "+-").split("+"):
            if term:
                a, b = term.split("/")
                total += int(a) * (2520 // int(b))
        d = gcd(total, 2520)
        return f"{total // d}/{2520 // d}"
```

## 边界与验证

负号随分子一起解析。结果为零时最大公因数等于分母，最终自然得到 0/1。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 最大公约数 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
