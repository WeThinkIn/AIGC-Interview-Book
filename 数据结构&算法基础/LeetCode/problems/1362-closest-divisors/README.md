# 1362. 最接近的因数

[力扣中国站原题](https://leetcode.cn/problems/closest-divisors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

寻找一对正整数，乘积为 n+1 或 n+2，且两数差值尽量小。

## 从平方根向下同时寻找两组因数

从 n+2 的整数平方根向下枚举较小因数，对每个候选先检查 n+1，再检查 n+2，遇到可整除的就返回。

## 为什么成立

对固定乘积，较小因数越大，商越小，两数越接近。两个乘积只差一，较大因数候选对应的商不可能大于更小候选的商。候选相同时优先较小乘积。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def closestDivisors(self, num):
        for x in range(isqrt(num + 2), 0, -1):
            if (num + 1) % x == 0:
                return [x, (num + 1) // x]
            if (num + 2) % x == 0:
                return [x, (num + 2) // x]
```

时间为 O(√n)，辅助空间为 O(1)。

## 边界与验证

n+2 恰好为完全平方数时可以立即得到差零。整数平方根避免浮点舍入误差。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 质因数分解

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
