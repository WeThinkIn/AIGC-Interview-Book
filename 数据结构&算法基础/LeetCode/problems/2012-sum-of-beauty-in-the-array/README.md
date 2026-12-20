# 2012. 数组美丽值求和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-beauty-in-the-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

对内部位置判断能否严格大于左边全部数且小于右边全部数，否则再比较相邻值，求美丽值总和。

## 比较左侧最大值和右侧最小值

预先逆序计算各后缀最小值。正向扫描时维护此前最大值，优先判断两侧全部元素的条件，失败时再检查左右两个邻居。

## 为什么成立

左侧最大值和右侧最小值分别代表两边最严格的约束。两者同时满足即可获得两分，否则邻居条件成立才能获得一分。

## Python 3 实现

```python
class Solution:
    def sumOfBeauties(self, nums):
        n = len(nums)
        suffix = [nums[-1]] * n
        for i in range(n - 2, 0, -1):
            suffix[i] = min(suffix[i + 1], nums[i])
        high = nums[0]
        total = 0
        for i in range(1, n - 1):
            x = nums[i]
            if high < x < suffix[i + 1]:
                total += 2
            elif nums[i - 1] < x < nums[i + 1]:
                total += 1
            if x > high:
                high = x
        return total
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

首尾不计分。两侧判断都排除当前位置，数值相等不满足严格递增。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
