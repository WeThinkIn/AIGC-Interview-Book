# 2008. 出租车的最大盈利

[力扣中国站原题](https://leetcode.cn/problems/maximum-earnings-from-taxi/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

出租车单向行驶，一次只能接一单，求行程收入与小费之和的最大值。

## 只记录使最优收入上升的下车点

订单按终点排序。在已有的收入纪录中二分上车点之前或恰好到达该点的最后一项，加上当前收入。只保存刷新最高收入的终点。

## 为什么成立

选当前订单时，前面的最后下车点必须不超过其上车点。收入没有提升的更晚终点不可能给未来带来更好选择，可以直接省略。跳过当前订单则沿用旧纪录。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def maxTaxiEarnings(self, n, rides):
        rides = sorted(rides, key=lambda q: q[1])
        ends = [0]
        profit = [0]
        for x, y, tip in rides:
            value = profit[bisect_right(ends, x) - 1] + y - x + tip
            if value > profit[-1]:
                if ends[-1] == y:
                    profit[-1] = value
                else:
                    ends.append(y)
                    profit.append(value)
        return profit[-1]
```

时间为 O(m log(m+1))，m 为订单数，辅助空间为 O(m)。

## 边界与验证

同一地点可以先下车再上车，二分时要包含相等位置。终点相同的记录只留最高收入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
