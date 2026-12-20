# 1300. 转变数组后最接近目标值的数组和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-mutated-array-closest-to-target/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

将所有超过某个整数的元素截为该值，使数组和最接近目标，差距相同取更小的整数。

## 排序后确定截断区间并按余数就近取整

从小到大扫描，假设剩余元素都被截成相同值。若它们按当前最小值计算仍然不足，就把这个最小值固定下来并从目标中扣除。否则按剩余平均值取最近整数。

## 为什么成立

已经固定的数小于其后任何可行截断值，无法再调高。首次达到目标的区段内总和是斜率为剩余个数的线性函数，最接近目标只需比较平均值两侧的整数。

## Python 3 实现

```python
class Solution:
    def findBestValue(self, arr, target):
        arr.sort()
        left = target
        n = len(arr)
        for i, x in enumerate(arr):
            count = n - i
            if x * count >= left:
                q, r = divmod(left, count)
                return q + int(2 * r > count)
            left -= x
        return arr[-1]
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

余数恰好为剩余个数的一半时取较小整数。总和始终不足时返回数组最大值。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
