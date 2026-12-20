# 852. 山脉数组的峰顶索引

[力扣中国站原题](https://leetcode.cn/problems/peak-index-in-a-mountain-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给出先严格上升再严格下降的数组，求峰顶下标。

## 利用相邻两项确定山峰方向

比较中点与右侧相邻元素。若还在上升，峰顶严格位于右侧，否则峰顶在中点或其左侧。

## 为什么成立

严格山脉只有一次从上升到下降的切换，区间每次都保留这个切换点。最终两个端点相遇时就是峰顶。

## Python 3 实现

```python
class Solution:
    def peakIndexInMountainArray(self, arr):
        lo, hi = 0, len(arr) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] < arr[mid + 1]:
                lo = mid + 1
            else:
                hi = mid
        return lo
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

下取整的中点只有在左右端点不相等时才访问下一项，保证不会越界。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 三分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
