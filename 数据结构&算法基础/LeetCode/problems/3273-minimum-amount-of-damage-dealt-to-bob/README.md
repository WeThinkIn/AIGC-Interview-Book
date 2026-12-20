# 3273. 对 Bob 造成的最少伤害

[力扣中国站原题](https://leetcode.cn/problems/minimum-amount-of-damage-dealt-to-bob/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3201-3300.md)

每项任务在完成之前每秒都会产生固定代价，每秒只能处理一项，求所有任务完成前的最小总代价。

## 按处理时长与单位时间代价的比值调度

把所需轮数向上取整得到处理时间 p，把每秒代价记作 w。按 p/w 从小到大处理，累计完成时刻乘以对应 w。

## 为什么成立

交换相邻的两项，其他完成时刻不变。先做 i 优于先做 j 的条件是 pᵢwⱼ≤pⱼwᵢ。按该次序排列可消去一切逆序，分散处理也无法使同一完成顺序下的任务更早完成。

## Python 3 实现

```python
class Solution:
    def minDamage(self, power, damage, health):
        jobs = [((h + power - 1) // power, d) for h, d in zip(health, damage)]
        jobs.sort(key=lambda job: job[0] / job[1])
        elapsed = total = 0
        for duration, rate in jobs:
            elapsed += duration
            total += elapsed * rate
        return total
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

最后一轮也计算代价。题面给出的 p、w 都不超过一万，不同比值至少相差一亿分之一，双精度足以排序。

本地通过 3 组公开输入和 62 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
