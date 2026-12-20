# 2279. 装满石头的背包的最大数量

[力扣中国站原题](https://leetcode.cn/problems/maximum-bags-with-full-capacity-of-rocks/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每个背包有容量和已有石头数，分配额外石头，使装满的背包数量最多。

## 先补齐缺口最小的背包

求出每个背包离装满还差几块石头，按缺口升序补齐，第一次发现预算不足就返回已完成数量。

## 为什么成立

想装满固定数量的背包，最少需要的石头数等于这些缺口中最小若干项之和。每次取最小缺口正好实现各数量下的最低费用，因此最先超预算时已达到上限。

## Python 3 实现

```python
class Solution:
    def maximumBags(self, capacity, rocks, additionalRocks):
        need = sorted(c - x for c, x in zip(capacity, rocks))
        for i, x in enumerate(need):
            if x > additionalRocks:
                return i
            additionalRocks -= x
        return len(need)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

已经装满的背包缺口为零，即使额外石头已用完也应计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
