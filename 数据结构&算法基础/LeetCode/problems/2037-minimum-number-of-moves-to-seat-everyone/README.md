# 2037. 使每位学生都有座位的最少移动次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-moves-to-seat-everyone/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每次可以让一名学生移动一个单位，求所有学生各占一个座位的最少移动次数。

## 将学生与座位分别排序后一一对应

独立排序学生位置和座位位置，按排序后的对应关系计算绝对距离之和。

## 为什么成立

若左边的学生去右边座位、右边学生去左边座位，互换目的地不会增加总路程。消去所有交叉分配后就得到按顺序一一对应的方案。

## Python 3 实现

```python
class Solution:
    def minMovesToSeat(self, seats, students):
        return sum(abs(x - y) for x, y in zip(sorted(seats), sorted(students)))
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

同一位置允许多个不同座位或学生，排序后每个元素仍分别参与分配。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 计数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
