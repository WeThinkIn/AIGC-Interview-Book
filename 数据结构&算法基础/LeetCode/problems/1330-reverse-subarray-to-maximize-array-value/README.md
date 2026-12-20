# 1330. 翻转子数组得到最大的数组值

[力扣中国站原题](https://leetcode.cn/problems/reverse-subarray-to-maximize-array-value/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

翻转一段连续子数组，让相邻元素差的绝对值总和尽可能大。

## 比较端点收益和两条边之间的间隔

内部相邻差不变。翻转前缀或后缀时枚举唯一变化的边。翻转内部区间时，把相邻两值视为数轴区间，记录下端最大值和上端最小值。

## 为什么成立

两条被切断的边若对应区间重叠，重新配对不会产生正增益。若区间分离，两个新差的和比原来多出两倍间隔，最大间隔由最大的下端和最小的上端给出。

## Python 3 实现

```python
from itertools import pairwise


class Solution:
    def maxValueAfterReverse(self, nums):
        base = gain = 0
        low, high = -float("inf"), float("inf")
        first, last = nums[0], nums[-1]
        for x, y in pairwise(nums):
            diff = abs(x - y)
            base += diff
            gain = max(gain, abs(first - y) - diff, abs(last - x) - diff)
            if x > y:
                x, y = y, x
            low = max(low, x)
            high = min(high, y)
        return base + max(gain, 2 * (low - high))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

长度为一的翻转保持原值，因此收益下限为零。翻转抵达数组边界时必须单独处理。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
