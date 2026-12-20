# 2285. 道路的最大总重要性

[力扣中国站原题](https://leetcode.cn/problems/maximum-total-importance-of-roads/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

把一到 n 的整数各用一次分给城市，使所有道路两端权值之和最大。

## 按城市度数从低到高分配权值

统计每个城市连接的道路条数，度数排序后依次乘上一到 n 并求和。

## 为什么成立

每座城市的权值会在每条相连道路上出现一次，目标就是度数和权值的乘积之和。若度数较高却得到较小权值，交换二者只会提高或保持总分。

## Python 3 实现

```python
class Solution:
    def maximumImportance(self, n, roads):
        degree = [0] * n
        for x, y in roads:
            degree[x] += 1
            degree[y] += 1
        degree.sort()
        return sum(i * d for i, d in enumerate(degree, 1))
```

时间为 O(n log n + m)，辅助空间为 O(n)。

## 边界与验证

相同度数的城市之间任意分配都等价，孤立城市也必须分到一个权值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 图 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
