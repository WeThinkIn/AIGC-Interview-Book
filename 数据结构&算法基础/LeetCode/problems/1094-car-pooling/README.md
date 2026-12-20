# 1094. 拼车

[力扣中国站原题](https://leetcode.cn/problems/car-pooling/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

车辆沿单一方向前进，判断能否完成全部上下车安排且不超过载客量。

## 用起终点差分统计各段乘客人数

为每趟行程在上车位置增加人数，在下车位置减去人数。按站点由小到大累加变化量并核对容量。

## 为什么成立

在位置 x 之后仍在车上的行程正是起点不晚于 x 且终点晚于 x 的行程，差分前缀和恰好统计这些人数。

## Python 3 实现

```python
class Solution:
    def carPooling(self, trips, capacity):
        changes = [0] * 1001
        for k, a, b in trips:
            changes[a] += k
            changes[b] -= k
        used = 0
        for x in changes:
            used += x
            if used > capacity:
                return False
        return True
```

时间为 O(n+U)，辅助空间为 O(U)，U 为站点范围。

## 边界与验证

同站下车和上车按净变化处理，可以立刻复用腾出的座位。载客人数正好等于容量时允许通过。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和 · 排序 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
