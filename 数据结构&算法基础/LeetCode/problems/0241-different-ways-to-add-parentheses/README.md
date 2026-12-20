# 241. 为运算表达式设计优先级

[力扣中国站原题](https://leetcode.cn/problems/different-ways-to-add-parentheses/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/different-ways-to-add-parentheses/submissions/764040111/)已核对 25/25 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 48.31%。 [查看同语言对比](../../官方判题.md)

用不同括号顺序计算只含加减乘与非负整数的表达式，返回所有结果并保留重复值。

## 枚举最后执行的运算，缓存左右子表达式

枚举区间中的每个运算符作为最后一步，对它两侧的子区间递归求值，再把每对左右结果按该运算组合。没有运算符时将整个区间解析成一个数。

## 为什么成立

每种完整加括号的方式都有唯一的最后运算符，它把表达式划分为两个独立子问题。枚举所有分界和左右结果组合，没有遗漏或重复计算同一树形。P 为缓存的结果条目总数。

## Python 3 实现

```python
from functools import cache


class Solution:
    def diffWaysToCompute(self, expression):
        @cache
        def solve(left, right):
            out = []
            for i in range(left, right):
                op = expression[i]
                if op.isdigit():
                    continue
                for a in solve(left, i):
                    for b in solve(i + 1, right):
                        out.append(
                            a + b if op == "+" else a - b if op == "-" else a * b
                        )
            return out or [int(expression[left:right])]

        return solve(0, len(expression))
```

时间为 O(n³+P)，辅助空间为 O(n²+P)。

## 边界与验证

两个不同括号方案可能得出相同数值，不能用集合去重。连续数字必须整体作为一个操作数。

本地通过 2 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 记忆化 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
