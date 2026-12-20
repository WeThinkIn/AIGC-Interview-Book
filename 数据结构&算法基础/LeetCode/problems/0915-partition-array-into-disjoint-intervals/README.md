# 915. 分割数组

[力扣中国站原题](https://leetcode.cn/problems/partition-array-into-disjoint-intervals/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

将数组切为两个非空连续段，使左边每个数都不大于右边每个数，并使左段最短。

## 遇到较小元素时强制延长左段

记下已确定左段的最大值和已扫描前缀的最大值。发现比左段最大值更小的数时，把左段扩到这里并更新界限。

## 为什么成立

每次延长都由一个不能留在右段的数迫使发生，此前任何切点都不可行。扫描完成后，最后一次延长之后的数均不小于左段最大值。

## Python 3 实现

```python
class Solution:
    def partitionDisjoint(self, nums):
        end = 0
        left = mx = nums[0]
        for i, x in enumerate(nums):
            if x < left:
                end = i
                left = mx
            elif x > mx:
                mx = x
        return end + 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等时不要求扩大左段。题目保证存在非空右段。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
