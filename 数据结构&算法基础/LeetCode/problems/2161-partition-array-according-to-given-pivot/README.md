# 2161. 根据给定数字划分数组

[力扣中国站原题](https://leetcode.cn/problems/partition-array-according-to-given-pivot/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

按小于、等于、大于指定值分成三段，保持各段内原有的相对顺序。

## 预填分界值并从两端稳定写入

先把结果数组全部填成分界值，正序读入较小值并从左写入，倒序读入较大值并从右写入。

## 为什么成立

小值按原顺序从左向右放置，大值的读取和写入都反向，最终次序也与原来一致。剩下的中间位置恰好对应所有等于分界值的元素。

## Python 3 实现

```python
class Solution:
    def pivotArray(self, nums, pivot):
        ans = [pivot] * len(nums)
        left = 0
        right = len(nums) - 1
        for x in nums:
            if x < pivot:
                ans[left] = x
                left += 1
        for x in reversed(nums):
            if x > pivot:
                ans[right] = x
                right -= 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计结果数组。

## 边界与验证

一侧没有元素时相应指针不移动。全部相等时预填结果就是答案。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
