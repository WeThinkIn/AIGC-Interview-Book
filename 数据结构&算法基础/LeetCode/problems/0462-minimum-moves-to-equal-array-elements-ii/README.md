# 462. 最小操作次数使数组元素相等 II

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements-ii/submissions/764050789/)已核对 33/33 个用例。运行时间 2 ms，击败 **87.17%**，内存 20.1 MB，击败 81.72%。 [查看同语言对比](../../官方判题.md)

每次将一个整数增一或减一，求使数组相等的最少操作数。

## 取中位数最小化绝对偏差和

排序后取中间位置的数作为公共目标，累加所有元素与它的绝对差。

## 为什么成立

将最小与最大、次小与次大依次配对。每对到目标的距离和至少是两数之差，目标落在两者之间即可达到。中位数同时处在所有配对区间内。

## Python 3 实现

```python
class Solution:
    def minMoves2(self, nums):
        nums.sort()
        mid = nums[len(nums) // 2]
        return sum(abs(x - mid) for x in nums)
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

偶数长度时两个中间值之间的任一整数都最优。排序会改写输入数组。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
