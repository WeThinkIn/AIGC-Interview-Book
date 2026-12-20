# 2134. 最少交换次数来组合所有的 1 II

[力扣中国站原题](https://leetcode.cn/problems/minimum-swaps-to-group-all-1s-together-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

可交换任意两个位置，使环形数组中的所有 1 连在一起，求最少交换次数。

## 环形定长窗口求最多已有的 1

设共有 k 个 1，维护长度为 k 的滑动窗口，经过数组末尾后从开头继续补入。记录窗口中 1 的最大数量。

## 为什么成立

固定目标窗口后，里面有多少个零，外面就有多少个一。每次交换最多填一个空位，逐个与外侧的一交换恰能达到下界。

## Python 3 实现

```python
class Solution:
    def minSwaps(self, nums):
        k = sum(nums)
        if k < 2 or k == len(nums):
            return 0
        count = sum(nums[i] for i in range(k))
        best = count
        left = 0
        for right in range(k, len(nums)):
            count += nums[right] - nums[left]
            left += 1
            if count > best:
                best = count
        for right in range(k - 1):
            count += nums[right] - nums[left]
            left += 1
            if count > best:
                best = count
        return k - best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全零、全一或只有一个一都无需交换。第二段扫描只补足跨过首尾的窗口。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
