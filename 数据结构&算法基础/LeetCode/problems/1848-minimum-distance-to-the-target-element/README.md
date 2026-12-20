# 1848. 到目标元素的最小距离

[力扣中国站原题](https://leetcode.cn/problems/minimum-distance-to-the-target-element/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

找出数组中等于目标值的位置与指定起点之间的最小绝对距离。

## 从起点向两侧逐圈检查

按距离从零开始依次检查左右两个位置，超出数组的位置直接跳过，首次找到目标时立即返回。

## 为什么成立

每次检查的两个位置恰好是距离为当前值的全部合法位置。较小距离都已经检查过，所以第一次命中即最短距离 d。

## Python 3 实现

```python
class Solution:
    def getMinDistance(self, nums, target, start):
        for d in range(max(start + 1, len(nums) - start)):
            if start >= d and nums[start - d] == target:
                return d
            if start + d < len(nums) and nums[start + d] == target:
                return d
```

时间为 O(d+1)，辅助空间为 O(1)。

## 边界与验证

起点本身也可能等于目标。Python 允许负下标，访问左侧之前必须先检查边界。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
