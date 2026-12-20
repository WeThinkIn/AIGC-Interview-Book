# 2200. 找出数组中的所有 K 近邻下标

[力扣中国站原题](https://leetcode.cn/problems/find-all-k-distant-indices-in-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

返回与某个目标值所在下标相距最多 k 的所有下标，要求升序且无重复。

## 按顺序合并目标下标的覆盖区间

每遇到一次目标值，就得到以它为中心、向左右各扩 k 的区间。从区间左端和上一次覆盖终点之后的较大位置开始输出，随后更新终点。

## 为什么成立

目标位置递增时区间的左右端点都不会后退。与先前区间重叠的部分已经输出，新增部分只可能是当前区间的一个后缀，因此每个符合条件的下标恰好写入一次。

## Python 3 实现

```python
class Solution:
    def findKDistantIndices(self, nums, key, k):
        ans = []
        start = 0
        for i, x in enumerate(nums):
            if x == key:
                end = min(len(nums), i + k + 1)
                ans.extend(range(max(start, i - k), end))
                start = end
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计结果数组。

## 边界与验证

下标区间要截在数组范围内。目标值密集时可直接跳过已经覆盖的前缀。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
