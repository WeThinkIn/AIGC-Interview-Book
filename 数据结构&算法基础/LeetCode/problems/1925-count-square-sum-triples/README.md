# 1925. 统计平方和三元组的数目

[力扣中国站原题](https://leetcode.cn/problems/count-square-sum-triples/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计三个正整数都不超过 n 且前两项平方和等于第三项平方的有序三元组。

## 只枚举较短直角边并检查平方表

预存一到 n 的平方。枚举 a 小于 b 的两条直角边，用斜边上限限制 b 的最大值，再查询平方和是否存在。

## 为什么成立

两条正整数直角边不可能相等，否则斜边为它们的根号二倍。固定较小边即可避免重复，交换两边得到另一种合法次序，结果乘二。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def countTriples(self, n):
        squares = {x * x for x in range(1, n + 1)}
        count = 0
        for a in range(1, n):
            aa = a * a
            for b in range(a + 1, isqrt(n * n - aa) + 1):
                count += aa + b * b in squares
        return 2 * count
```

时间为 O(n²) 期望，辅助空间为 O(n)。

## 边界与验证

只计正整数，斜边恰好等于 n 时也要计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
