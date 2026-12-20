# 1471. 数组中的 k 个最强值

[力扣中国站原题](https://leetcode.cn/problems/the-k-strongest-values-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

按与指定中位数的距离选出最强的 k 个数，距离相等时优先较大数值。

## 从有序数组两端挑选离中位数较远的值

升序排序后取下中位数。每步比较中位数到两端的有向距离，弹出更远的端点，相等时取右端。

## 为什么成立

区间内绝对距离的最大值一定落在两端。当剩余元素全在中位数一侧时，另一方向的有向距离非正，仍会选出正确的最远端。

## Python 3 实现

```python
class Solution:
    def getStrongest(self, arr, k):
        arr.sort()
        mid = arr[(len(arr) - 1) // 2]
        l, r = 0, len(arr) - 1
        out = []
        for _ in range(k):
            if mid - arr[l] > arr[r] - mid:
                out.append(arr[l])
                l += 1
            else:
                out.append(arr[r])
                r -= 1
        return out
```

时间为 O(n log n)，辅助空间为 O(n)，含排序工作区。

## 边界与验证

偶数个元素时用较小的中位数。相同值出现多次时各占一个名额。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
