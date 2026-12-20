# 2574. 左右元素和的差值

[力扣中国站原题](https://leetcode.cn/problems/left-and-right-sum-differences/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

对每个位置计算左侧元素和与右侧元素和的绝对差。

## 一次扫描维护右和减左和

初始把全部数放在右边。每次先从右边移出当前元素，记录差值的绝对值，再把当前元素移到左侧。

## 为什么成立

移出右侧和移入左侧都会让右和减左和减少当前数，两次操作之间的差值正好不含当前项。

## Python 3 实现

```python
class Solution:
    def leftRightDifference(self, nums):
        d = sum(nums)
        ans = []
        for x in nums:
            d -= x
            ans.append(abs(d))
            d -= x
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计返回数组。

## 边界与验证

首项的左边为空，末项的右边为空，均按零处理。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
