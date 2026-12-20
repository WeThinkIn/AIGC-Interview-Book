# 2552. 统计上升四元组

[力扣中国站原题](https://leetcode.cn/problems/count-increasing-quadruplets/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在排列中统计下标递增，数值按第一、第三、第二、第四项递增的四元组。

## 用第二个下标归集待完成的三元组

当前值从左向右扫描之前的下标 j。遇到较大的值时，把此前小于当前值的个数加到 j 的三元组计数。遇到较小的值时，用当前值补完 j 已有的三元组。

## 为什么成立

前一类情况把当前下标作为第三项，后一类把它作为第四项。排列没有相等值，两种用途在同一个 j 处互斥。每个合法四元组只在读到其第四项时累加一次。

## Python 3 实现

```python
class Solution:
    def countQuadruplets(self, nums):
        triple = [0] * len(nums)
        ans = 0
        for end, x in enumerate(nums):
            smaller = 0
            for j in range(end):
                if nums[j] < x:
                    ans += triple[j]
                    smaller += 1
                else:
                    triple[j] += smaller
        return ans
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

三元组数必须跨轮次保留，每一轮扫描的较小值计数则从零开始。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 数组 · 动态规划 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
