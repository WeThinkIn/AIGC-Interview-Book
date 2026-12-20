# 857. 雇佣 K 名工人的最低成本

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-hire-k-workers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

雇佣 k 名工人，按质量同比例支付且满足每个人最低工资，求最小成本。

## 按单位质量要求排序并保留最小质量和

把最低工资除以质量作为最低单位报酬，按它从小到大扫描。维护已可雇佣者中质量最小的 k 人，计算当前比例下的总成本。

## 为什么成立

固定一组人，其最低可行比例取决于其中最大的单位报酬要求。扫描到任意最优组的最高要求时，这一组都已可选，堆中的质量和不会更大，因此能得到最优成本。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def mincostToHireWorkers(self, quality, wage, k):
        team = []
        total = 0
        answer = float("inf")
        for ratio, q in sorted((w / q, q) for q, w in zip(quality, wage)):
            heappush(team, -q)
            total += q
            if len(team) > k:
                total += heappop(team)
            if len(team) == k:
                answer = min(answer, total * ratio)
        return answer
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

堆中用负质量实现最大堆，超员时移除质量最大者。只有人数恰好为 k 时才更新答案。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
