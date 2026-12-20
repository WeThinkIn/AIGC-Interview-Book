# 1665. 完成所有任务的最少初始能量

[力扣中国站原题](https://leetcode.cn/problems/minimum-initial-energy-to-finish-tasks/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

任务有启动所需最低能量和实际消耗，求能以某种次序完成所有任务的最小初始能量。

## 按最低要求与实际消耗之差逆推初始能量

实际执行时优先处理最低要求减实际消耗较大的任务。为了从尾部逆推，按该差值升序扫描，取启动门槛和完成后所需能量加消耗两者的最大值。

## 为什么成立

两项任务 A、B 连续执行要求至少 max(门槛A，消耗A+门槛B)。当 A 的门槛减消耗更大时，此值不超过交换后的要求，而两者总消耗相同。相邻交换即可得到最优次序。

## Python 3 实现

```python
class Solution:
    def minimumEffort(self, tasks):
        tasks.sort(key=lambda pair: pair[1] - pair[0])
        need = 0
        for actual, minimum in tasks:
            need = max(minimum, actual + need)
        return need
```

时间为 O(n log n)，辅助空间为 O(n)，排序工作区。

## 边界与验证

最低门槛可以等于实际消耗。排序将改变输入中任务的顺序。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
