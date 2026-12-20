# 853. 车队

[力扣中国站原题](https://leetcode.cn/problems/car-fleet/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

车辆不可超车，追上前车就一起行驶，求最终形成多少车队。

## 由近到远比较原始到达时间

按离终点由近到远处理车辆，保存刚形成的车队到终点所需时间，用剩余距离和速度的交叉乘积进行比较。

## 为什么成立

后车独自到达的时刻若不晚于前队，就能在终点前或恰好在终点追上。否则只能成为新车队，后面更远的车也无法绕过它。

## Python 3 实现

```python
class Solution:
    def carFleet(self, target, position, speed):
        fleet = 0
        distance, rate = 0, 1
        for pos, v in sorted(zip(position, speed), reverse=True):
            gap = target - pos
            if gap * rate > distance * v:
                fleet += 1
                distance, rate = gap, v
        return fleet
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

同时到达属于同一车队。交叉乘法避免两个接近的有理数被舍入为相同值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 排序 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
