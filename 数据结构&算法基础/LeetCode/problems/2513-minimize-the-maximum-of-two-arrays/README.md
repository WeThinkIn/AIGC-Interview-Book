# 2513. 最小化两个数组中的最大值

[力扣中国站原题](https://leetcode.cn/problems/minimize-the-maximum-of-two-arrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

分别为两组挑选指定数量的正整数，每组避开自己的除数倍数，两组合计也不允许重复，求最小可能的最大值。

## 直接求三类可用数量对应的最小上界

一个除数 d 每连续 d 个数排除一个，其余数中的第 k 个等于 k 加上 (k−1) 整除 (d−1)。分别对两组的需求应用该公式，再对总需求排除两个除数的公倍数，取三个结果中的最大值。

## 为什么成立

每组各自的可用数必须足够，两者的可用并集也必须容下全部需求，这是三个必要下界。先分别使用只能给一边的数，不足部分再从共用数中分配，三个条件同时满足就保证不会发生争抢。

## Python 3 实现

```python
from math import lcm


class Solution:
    def minimizeSet(self, divisor1, divisor2, uniqueCnt1, uniqueCnt2):
        def bound(k, d):
            return k + (k - 1) // (d - 1)

        return max(
            bound(uniqueCnt1, divisor1),
            bound(uniqueCnt2, divisor2),
            bound(uniqueCnt1 + uniqueCnt2, lcm(divisor1, divisor2)),
        )
```

时间为 O(log(min(d₁,d₂)+1))，辅助空间为 O(1)。

## 边界与验证

两除数相同时总需求给出最紧约束。共同禁用的数是最小公倍数的倍数，即便两除数不互质也适用。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找 · 数论 · 容斥原理

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
