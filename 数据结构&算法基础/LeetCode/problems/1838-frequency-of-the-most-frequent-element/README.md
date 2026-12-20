# 1838. 最高频元素的频数

[力扣中国站原题](https://leetcode.cn/problems/frequency-of-the-most-frequent-element/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每次操作将一个元素加一，求至多 k 次操作后某个数最多能出现多少次。

## 用只增长的排序窗口维护最高频次

排序后以右端值为目标，计算把窗口内所有数增大到该值的费用。若超过预算，只移去最左一项使窗口长度保持原纪录，否则将纪录增加一。

## 为什么成立

固定目标和数量时选离它最近且不超过它的值最省，目标可取所选数的最大值。加入一个数最多使历史最佳长度增加一，只需检验这个新长度能否实现，失败时保留旧长度即可。

## Python 3 实现

```python
class Solution:
    def maxFrequency(self, nums, k):
        a = sorted(nums)
        left = total = 0
        for i, x in enumerate(a):
            total += x
            if x * (i - left + 1) - total > k:
                total -= a[left]
                left += 1
        return len(a) - left
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

失败后的窗口可能仍超预算，窗口长度表示此前可实现的纪录。不能据此直接返回末尾区间作为方案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
