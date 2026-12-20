# 2016. 增量元素之间的最大差值

[力扣中国站原题](https://leetcode.cn/problems/maximum-difference-between-increasing-elements/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求后一个元素严格大于前一个元素时，两者差值能达到的最大值。

## 用历史最小值计算严格正增量

顺序扫描，记录已见最低值。遇到更大的数才更新差值纪录，遇到更小的数更新最低值。

## 为什么成立

固定较晚的元素时，较早的最小值给出最大的可行差。若它也不小于当前数，就没有以当前项结尾的正增量。

## Python 3 实现

```python
class Solution:
    def maximumDifference(self, nums):
        low = nums[0]
        best = -1
        for x in nums:
            if x < low:
                low = x
            elif x > low and x - low > best:
                best = x - low
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全部元素相同或数组非递增时返回负一，不能用零代表有效差值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
