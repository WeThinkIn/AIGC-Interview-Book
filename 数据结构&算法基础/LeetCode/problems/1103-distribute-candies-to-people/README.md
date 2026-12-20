# 1103. 分糖果 II

[力扣中国站原题](https://leetcode.cn/problems/distribute-candies-to-people/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

从一颗开始逐次多发一颗糖，按人循环直至糖耗尽，求每人的总数量。

## 用三角数反推完整发放次数

用整数平方根计算能完整发出一到 t 颗糖的最大 t。将 t 除以人数得到完整轮数和最后一轮完整领取人数，逐人按等差数列求和，最后分配零头。

## 为什么成立

每人每轮获得的数量增加 n。完整轮次合并计算后，余下的完整发放依次落在前 r 人，下一人恰好拿走最后不足额的余糖。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def distributeCandies(self, candies, num_people):
        n = num_people
        t = (isqrt(8 * candies + 1) - 1) // 2
        cycles, r = divmod(t, n)
        base = n * cycles * (cycles - 1) // 2
        out = [cycles * (i + 1) + base for i in range(n)]
        for i in range(r):
            out[i] += cycles * n + i + 1
        out[r] += candies - t * (t + 1) // 2
        return out
```

时间为 O(n)，n 为人数，辅助空间为 O(1)，不含输出。

## 边界与验证

糖果数可能很大，整数平方根可避免恰为三角数时的舍入偏差。零头为零时累加零即可。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
