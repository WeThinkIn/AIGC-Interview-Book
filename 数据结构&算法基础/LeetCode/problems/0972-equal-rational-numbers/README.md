# 972. 相等的有理数

[力扣中国站原题](https://leetcode.cn/problems/equal-rational-numbers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断两段有限或循环小数是否表示同一个有理数。

## 将循环小数精确还原为分数

先合并整数和非循环小数部分，除以对应的十次幂。循环部分按等比级数转成分数，两者相加后直接比较。

## 为什么成立

长度为 r 的循环节按整数 v 读取，紧跟小数点时贡献 v/(10ʳ−1)。若前面有 f 个小数位，再除以 10ᶠ 即可。

## Python 3 实现

```python
from fractions import Fraction


class Solution:
    def isRationalEqual(self, s, t):
        def parse(text):
            whole, _, decimal = text.partition(".")
            fixed, _, cycle = decimal.partition("(")
            num = Fraction(int(whole + fixed), 10 ** len(fixed))
            if cycle:
                part = cycle[:-1]
                num += Fraction(int(part), (10 ** len(part) - 1) * 10 ** len(fixed))
            return num

        return parse(s) == parse(t)
```

时间为 给定短数字串下 O(1)，辅助空间为 O(1)。

## 边界与验证

循环节中的前导零决定周期长度，必须保留。循环九与进位后的有限小数可以直接比较相等。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
