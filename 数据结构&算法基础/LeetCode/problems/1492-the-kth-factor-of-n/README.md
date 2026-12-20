# 1492. n 的第 k 个因子

[力扣中国站原题](https://leetcode.cn/problems/the-kth-factor-of-n/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

返回正整数 n 按从小到大排列的第 k 个正因子。

## 先升序枚举小因子，再逆序取配对因子

先从一枚举到整数平方根处理所有小因子，再从平方根向下枚举，用商依次给出大因子。

## 为什么成立

每个正因子都能和商配成一对。小因子递减时对应商递增，两轮合起来正好按升序覆盖全部因子。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def kthFactor(self, n, k):
        last = isqrt(n)
        for i in range(1, last + 1):
            if n % i == 0:
                k -= 1
                if k == 0:
                    return i
        if last * last == n:
            last -= 1
        for i in range(last, 0, -1):
            if n % i == 0:
                k -= 1
                if k == 0:
                    return n // i
        return -1
```

时间为 O(√n)，辅助空间为 O(1)。

## 边界与验证

完全平方数的平方根只计算一次。所有因子都用完还没到第 k 项时返回负一。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 数论 · 质因数分解

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
