# 2334. 元素值大于变化阈值的子数组

[力扣中国站原题](https://leetcode.cn/problems/subarray-with-elements-greater-than-varying-threshold/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

找任一连续子数组长度，使其中每个数都严格大于阈值除以该长度。

## 让每个最小值尝试可扩展的最长区间

把判定条件改写为最小值乘区间长度大于阈值。维护递增下标栈，在较小或相等元素出现时弹栈，根据新的栈顶和当前下标计算可用宽度。

## 为什么成立

取任一合法区间的最右最小值，它左边到严格更小值前、右边到不大于它的值前，都可保留当前最小值。弹栈时检查的范围包含原区间，长度只会更长，乘积不会变小。

## Python 3 实现

```python
class Solution:
    def validSubarraySize(self, nums, threshold):
        stack = [-1]
        n = len(nums)
        for i in range(n + 1):
            while len(stack) > 1 and (i == n or nums[stack[-1]] >= nums[i]):
                x = nums[stack.pop()]
                length = i - stack[-1] - 1
                if x * length > threshold:
                    return length
            stack.append(i)
        return -1
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

必须使用严格大于。相等时弹旧位置让较右的副本继续扩展，扫描末尾统一结算。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 并查集 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
