# 1012. 至少有 1 位重复的数字

[力扣中国站原题](https://leetcode.cn/problems/numbers-with-repeated-digits/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

求一到 n 内十进制数字至少重复一次的正整数个数。

## 用不重复数字排列数求补集

先统计没有重复数字的数。短于 n 的情况按首位九种选择和其余数位排列计数。相同长度时逐位枚举首个小于 n 的数字。

## 为什么成立

每个合法的较小数只会归入一个首个不同位置。前缀选过的数字不得再用，后缀只需从剩余数字中按序无重复选择。最后用 n 减去这些互异数。

## Python 3 实现

```python
from math import perm


class Solution:
    def numDupDigitsAtMostN(self, n):
        s = str(n)
        d = len(s)
        unique = sum(9 * perm(9, i - 1) for i in range(1, d))
        used = set()
        for i, c in enumerate(s):
            x = int(c)
            smaller = sum(k not in used for k in range(int(i == 0), x))
            unique += smaller * perm(9 - i, d - i - 1)
            if x in used:
                break
            used.add(x)
        else:
            unique += 1
        return n - unique
```

时间为 O(10d) 次数位检查，d≤10，辅助空间为 O(10+d)。

## 边界与验证

首位不能取零。前缀首次出现重复就停止沿 n 继续枚举，若全程无重复还需计入 n。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
