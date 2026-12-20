# 2270. 分割数组的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-split-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

把数组分成两个非空连续部分，求左边元素和不小于右边的分法数。

## 比较两倍前缀和与总和

求总和后依次将元素加入左部分，到倒数第二项为止。每当左侧和的两倍不小于总和时计数。

## 为什么成立

右侧和等于总和减去左侧和，把两边同加左侧和就得到所用不等式。每个合法分界点对应一次判断。

## Python 3 实现

```python
class Solution:
    def waysToSplitArray(self, nums):
        total = sum(nums)
        count = left = 0
        for i in range(len(nums) - 1):
            left += nums[i]
            count += 2 * left >= total
        return count
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组可含负数，不能根据当前比较结果提前结束。末项必须留给右侧。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
