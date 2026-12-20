# 2576. 求出最多标记下标

[力扣中国站原题](https://leetcode.cn/problems/find-the-maximum-number-of-marked-indices/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次配对两个未使用的数，要求大数至少是小数的两倍，求最多能标记多少个下标。

## 两半排序配对，先满足最小数

排序后让前半作为小数候选、后半作为大数候选。由小到大扫描大数，能配时就与最小的待配项配对。

## 为什么成立

存在 t 对时，把小数换成最小的 t 项、大数换成最大的 t 项不会破坏条件。当前大数若不够就无法配任何待配项，足够时优先满足最小项可把更大的候选留给以后。

## Python 3 实现

```python
class Solution:
    def maxNumOfMarkedIndices(self, nums):
        nums.sort()
        m = len(nums) // 2
        j = 0
        for i in range(len(nums) - m, len(nums)):
            if nums[j] * 2 <= nums[i]:
                j += 1
        return 2 * j
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

奇数长度时跳过中位项也能覆盖最大配对规模。每对标记两个下标。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
