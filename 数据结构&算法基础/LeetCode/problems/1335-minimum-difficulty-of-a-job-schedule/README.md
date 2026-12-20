# 1335. 工作计划的最低难度

[力扣中国站原题](https://leetcode.cn/problems/minimum-difficulty-of-a-job-schedule/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

保持工作顺序分成恰好 d 个非空工作日，让各日最大难度之和最小。

## 单调栈合并末日最大难度相同的切分

每轮固定天数，按最后一天的最大难度将切分点分组。加入新工作时，把最大难度不超过它的组弹出并合并，只保留各组最小的前缀代价和累计最优值。

## 为什么成立

被合并的切分点现在都要支付同一个最大值，所以前缀代价最小者支配其余选择。未弹出的组最大值不变，栈顶的累计最优值代表其全部选择。每组至多入栈和出栈一次。

## Python 3 实现

```python
class Solution:
    def minDifficulty(self, jobDifficulty, d):
        n = len(jobDifficulty)
        if n < d:
            return -1
        old = [0] + [float("inf")] * n
        for day in range(1, d + 1):
            stack = []
            new = [float("inf")] * (n + 1)
            for i in range(day - 1, n):
                x = jobDifficulty[i]
                prefix = old[i]
                while stack and stack[-1][0] <= x:
                    prefix = min(prefix, stack.pop()[1])
                best = prefix + x
                if stack:
                    best = min(best, stack[-1][2])
                new[i + 1] = best
                stack.append((x, prefix, best))
            old = new
        return old[n]
```

时间为 O(nd)，辅助空间为 O(n)。

## 边界与验证

工作数少于天数时无解。第 i 天至少要完成 i 项工作，空前缀只有零天时合法。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
