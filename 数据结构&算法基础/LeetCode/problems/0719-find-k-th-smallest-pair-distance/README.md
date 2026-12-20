# 719. 找出第 K 小的数对距离

[力扣中国站原题](https://leetcode.cn/problems/find-k-th-smallest-pair-distance/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/find-k-th-smallest-pair-distance/submissions/764154963/)已核对 21/21 个用例。运行时间 29 ms，击败 **66.17%**，内存 19.8 MB，击败 33.08%。 [查看同语言对比](../../官方判题.md)

求所有不同下标组成的数对中第 k 小的绝对差。

## 二分距离，用单向滑窗统计数对

升序排序后对距离二分。固定右端，左端一直前进到差不超过阈值，此时两端下标之差就是以当前数结尾的合法数对数。

## 为什么成立

右端增加时，原来相差过大的左端仍然不合法，因此每轮计数只需线性扫描。阈值变大，满足条件的数对数不会减少，首次达到 k 的阈值就是所求。

## Python 3 实现

```python
class Solution:
    def smallestDistancePair(self, nums, k):
        a = sorted(nums)
        lo, hi = 0, a[-1] - a[0]
        while lo < hi:
            d = (lo + hi) // 2
            left = count = 0
            for right, x in enumerate(a):
                while x - a[left] > d:
                    left += 1
                count += right - left
                if count >= k:
                    break
            if count >= k:
                hi = d
            else:
                lo = d + 1
        return lo
```

时间为 O(n log n+n log(D+1))，D 为最大值与最小值之差，辅助空间为 O(n)。

## 边界与验证

相同数值在不同位置产生的零距离也要统计。达到 k 后无需为本轮继续计数。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
