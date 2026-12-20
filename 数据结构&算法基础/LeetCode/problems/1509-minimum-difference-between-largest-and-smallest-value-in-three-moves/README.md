# 1509. 三次操作后最大值与最小值的最小差

[力扣中国站原题](https://leetcode.cn/problems/minimum-difference-between-largest-and-smallest-value-in-three-moves/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

至多改写三个数组元素，使最终最大值与最小值的差最小。

## 枚举三次修改在两端的分配

保留最小四项和最大四项。依次尝试修改最小的 i 个以及最大的 3−i 个，检查剩余极差。

## 为什么成立

若希望把全部值限制在某个区间，只有区间外的两端元素必须改动。被改的值都可以放回区间内，因此枚举两端总计三个名额足以覆盖最优情况。

## Python 3 实现

```python
from heapq import nlargest, nsmallest


class Solution:
    def minDifference(self, nums):
        if len(nums) <= 4:
            return 0
        small = nsmallest(4, nums)
        large = nlargest(4, nums)
        return min(large[3 - i] - small[i] for i in range(4))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最多四项时可让其他值全部等于保留的一项。相同数值也需按下标计算次数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
