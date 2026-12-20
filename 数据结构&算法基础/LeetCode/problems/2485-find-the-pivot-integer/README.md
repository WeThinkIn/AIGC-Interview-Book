# 2485. 找出中枢整数

[力扣中国站原题](https://leetcode.cn/problems/find-the-pivot-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

找出一个正整数，使从一到它的累加和等于从它到 n 的累加和。

## 用整数平方根检验三角数

求一至 n 的总和，取其整数平方根，再检查平方是否恰好还原总和。

## 为什么成立

中枢值 x 同时出现在两段中。左段和加上从一到 x−1 的和应等于一到 n 的总和，前两项相加恰好是 x²，因此存在解等价于总和是完全平方数。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def pivotInteger(self, n):
        total = n * (n + 1) // 2
        x = isqrt(total)
        return x if x * x == total else -1
```

时间为 O(1)，按题面整数范围，辅助空间为 O(1)。

## 边界与验证

n 为一时一就是答案。整数平方根只给出向下取整结果，还需要精确验算。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
