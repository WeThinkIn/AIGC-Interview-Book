# 2477. 到达首都的最少油耗

[力扣中国站原题](https://leetcode.cn/problems/minimum-fuel-cost-to-report-to-the-capital/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每个城市有一名代表和一辆车，可沿树形道路拼车，求全体代表到首都最少消耗的燃料。

## 从非首都叶子逐层合并代表人数

从首都以外的叶子开始向内剥离。每个叶子带着已汇聚的人数，通过唯一剩余边所需车辆数由人数除以座位数向上取整，把这些人加入相邻城市。

## 为什么成立

子树中的全部代表必须经过通往父节点的唯一一条边，每辆车载客有限，因此向上取整是这条边的下界。在经过每个城市时重新拼车即可让各条边都达到下界。

## Python 3 实现

```python
class Solution:
    def minimumFuelCost(self, roads, seats):
        n = len(roads) + 1
        adj = [[] for _ in range(n)]
        degree = [0] * n
        for u, v in roads:
            adj[u].append(v)
            adj[v].append(u)
            degree[u] += 1
            degree[v] += 1
        count = [1] * n
        queue = [i for i in range(1, n) if degree[i] == 1]
        fuel = 0
        for u in queue:
            degree[u] = 0
            fuel += (count[u] + seats - 1) // seats
            for v in adj[u]:
                if degree[v]:
                    count[v] += count[u]
                    degree[v] -= 1
                    if v and degree[v] == 1:
                        queue.append(v)
                    break
        return fuel
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

首都不需要离开自身，不能当作待移除叶子。只有一个城市时总油耗为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
