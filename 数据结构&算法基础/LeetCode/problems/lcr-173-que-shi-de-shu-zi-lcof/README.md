# LCR 173. 点名

[力扣中国站原题](https://leetcode.cn/problems/que-shi-de-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

连续编号中仅缺失一个学号，已知其余学号升序排列，求缺失编号。

## 寻找第一个学号与下标不相同的位置

缺席编号之前的学号都等于下标，从缺席处开始，后面的学号会比下标大一。在左闭右开区间二分寻找第一次不相等的位置。

## 为什么成立

数组中只缺一个编号，学号与下标的差只会从零变成一，不会反向变化。分界位置恰好是缺少的学号。

## Python 3 实现

```python
class Solution:
    def takeAttendance(self, records):
        lo, hi = 0, len(records)
        while lo < hi:
            mid = (lo + hi) // 2
            if records[mid] == mid:
                lo = mid + 1
            else:
                hi = mid
        return lo
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

若缺失的是最后一位，数组中所有项都等于下标，返回数组长度正好正确。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
