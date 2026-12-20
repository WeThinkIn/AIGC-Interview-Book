# 826. 安排工作以达到最大收益

[力扣中国站原题](https://leetcode.cn/problems/most-profit-assigning-work/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每名工人至多做一项不超过其能力的工作，同一工作可重复选择，求总利润最大值。

## 按能力排序后单向解锁工作

将工作按难度、工人按能力排序。从弱到强处理工人，逐步纳入新的可行工作，维护迄今最高利润。

## 为什么成立

能力增加时可行集合只会扩大。相同工作能由多人完成，一个工人的选择不限制其他工人，所以独立选最大利润就达到全局最优。

## Python 3 实现

```python
class Solution:
    def maxProfitAssignment(self, difficulty, profit, worker):
        jobs = sorted(zip(difficulty, profit))
        best = answer = i = 0
        for skill in sorted(worker):
            while i < len(jobs) and jobs[i][0] <= skill:
                best = max(best, jobs[i][1])
                i += 1
            answer += best
        return answer
```

时间为 O(n log n+m log m)，辅助空间为 O(n+m)。

## 边界与验证

没有任何可做工作时贡献零。排序后必须保留难度与利润的对应关系。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
