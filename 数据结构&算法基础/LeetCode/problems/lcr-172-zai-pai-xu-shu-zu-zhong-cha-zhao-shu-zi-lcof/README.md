# LCR 172. 统计目标成绩的出现次数

[力扣中国站原题](https://leetcode.cn/problems/zai-pai-xu-shu-zu-zhong-cha-zhao-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在非降序成绩表中统计目标值出现了几次。

## 二分定位等于目标的半开区间

分别求出第一个不小于目标的下标，以及第一个严格大于目标的下标。用第二个位置减去第一个位置。

## 为什么成立

有序性保证所有相等元素连成一段。左边界之前都小于目标，右边界起都大于目标，两者之间恰好是全部匹配项。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def countTarget(self, scores, target):
        return bisect_right(scores, target) - bisect_left(scores, target)
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

若目标缺失，两次二分会落在同一个插入位置，结果自然为零。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
