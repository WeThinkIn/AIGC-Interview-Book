# 658. 找到 K 个最接近的元素

[力扣中国站原题](https://leetcode.cn/problems/find-k-closest-elements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/find-k-closest-elements/submissions/764151550/)已核对 70/70 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.3 MB，击败 89.96%。 [查看同语言对比](../../官方判题.md)

在有序数组中找距离目标最近的 k 个数，同距选较小者。

## 二分长度为 k 的窗口左端点

相邻窗口只有一进一出两个元素不同。比较当前位置的左端与窗口右侧新元素距 x 的有向差，确定最优窗口是否在右侧。

## 为什么成立

比两个已选数更靠中间的元素不会更远，因此总有连续窗口最优。左右端点之和随窗口右移不减，是否值得继续右移的判断具有单调性。

## Python 3 实现

```python
class Solution:
    def findClosestElements(self, arr, k, x):
        lo, hi = 0, len(arr) - k
        while lo < hi:
            mid = (lo + hi) // 2
            if x - arr[mid] > arr[mid + k] - x:
                lo = mid + 1
            else:
                hi = mid
        return arr[lo : lo + k]
```

时间为 O(log(n−k+1)+k)，辅助空间为 O(1)，不计输出。

## 边界与验证

相等时保留左侧窗口。比较式用有向差，可以正确应对两端都在目标同侧以及重复值。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
