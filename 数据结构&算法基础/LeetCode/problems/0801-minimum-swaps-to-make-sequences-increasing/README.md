# 801. 使序列递增的最小交换次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-swaps-to-make-sequences-increasing/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

只允许交换两数组同一位置的一对值，求使两数组都严格递增的最少交换次数。

## 按当前位置是否交换压缩前缀状态

对每个前缀保留末端不交换、交换两种最小代价。相邻两列同向递增时可保持操作相同，交叉递增时可令操作相反。

## 为什么成立

扩展前缀只需要检查最后两列的大小关系，两列的交换选择一共四种，恰好由同向和交叉两组条件覆盖。每种合法转移只在当前列交换时多付一次代价。

## Python 3 实现

```python
class Solution:
    def minSwap(self, nums1, nums2):
        keep, swap = 0, 1
        for i in range(1, len(nums1)):
            a = b = len(nums1) + 1
            if nums1[i] > nums1[i - 1] and nums2[i] > nums2[i - 1]:
                a, b = keep, swap + 1
            if nums1[i] > nums2[i - 1] and nums2[i] > nums1[i - 1]:
                a, b = min(a, swap), min(b, keep + 1)
            keep, swap = a, b
        return min(keep, swap)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

同向和交叉条件可能同时成立，不能用互斥分支。首列交换与不交换的代价分别是一和零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
