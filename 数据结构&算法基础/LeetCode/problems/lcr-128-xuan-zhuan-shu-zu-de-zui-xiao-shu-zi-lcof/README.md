# LCR 128. 库存管理 I

[力扣中国站原题](https://leetcode.cn/problems/xuan-zhuan-shu-zu-de-zui-xiao-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从由非降数组旋转得到的库存表中找出最小编号，允许值重复。

## 比较中点与右端点，重复时只收缩一格

中点较大时最小值一定落在其右侧，中点较小时保留左侧和中点。若与右端值相同，则只排除右端的一个副本。

## 为什么成立

无论中点与右端点的大小关系如何，缩短后的区间都保留至少一份最小值。相等时中点已经保存了与右端相同的值，删除右端安全。

## Python 3 实现

```python
class Solution:
    def inventoryManagement(self, stock):
        lo, hi = 0, len(stock) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if stock[mid] < stock[hi]:
                hi = mid
            elif stock[mid] > stock[hi]:
                lo = mid + 1
            else:
                hi -= 1
        return stock[lo]
```

时间为 无重复时 O(log n)，最坏 O(n)，辅助空间为 O(1)。

## 边界与验证

含大量相同值时可能无法一次排除半段，因此最坏时间为线性。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
