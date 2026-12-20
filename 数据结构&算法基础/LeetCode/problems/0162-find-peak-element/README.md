# 162. 寻找峰值

[力扣中国站原题](https://leetcode.cn/problems/find-peak-element/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/find-peak-element/submissions/764038621/)已核对 79/79 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 99.40%。 [查看同语言对比](../../官方判题.md)

相邻元素互不相同，返回任意一个严格高于两侧的峰值下标。

## 二分保留上坡指向的一侧

比较中点和它的右邻居。若向右上升，搜索右半段，否则保留中点及左半段。

## 为什么成立

每次保留区间的左端都高于其左邻、右端都高于其右邻，数组外视为负无穷。区间最大值因此一定是峰，收缩到单点时该位置就是答案。

## Python 3 实现

```python
class Solution:
    def findPeakElement(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < nums[mid + 1]:
                lo = mid + 1
            else:
                hi = mid
        return lo
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

下降时中点自身可能就是峰。循环条件保证中点始终有右邻居。

本地通过 2 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
