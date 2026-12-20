# 2197. 替换数组中的非互质数

[力扣中国站原题](https://leetcode.cn/problems/replace-non-coprime-numbers-in-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

将相邻的非互质数替换成最小公倍数，直到无法继续，返回最终数组。

## 栈顶反复合并相邻非互质数

依次读入每个数。只要它和栈顶公约数大于一，就弹出栈顶并把当前数更新成两者的最小公倍数，再向左检查。

## 为什么成立

已处理部分内部相邻元素都互质，新冲突只可能发生在与当前数相接的边界。每次合并都合法且缩短序列，循环结束时不存在冲突，题目的唯一性保证这就是所求结果。

## Python 3 实现

```python
from math import gcd


class Solution:
    def replaceNonCoprimes(self, nums):
        stack = []
        for x in nums:
            while stack:
                g = gcd(stack[-1], x)
                if g == 1:
                    break
                x = x // g * stack.pop()
            stack.append(x)
        return stack
```

时间为 O(n log U)，U 为过程中的最大值，辅助空间为 O(n)。

## 边界与验证

合并后可能引发连续回退。先除以最大公约数再乘另一项，值为一的元素不会被合并。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 数学 · 最大公约数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
