# 1986. 完成任务的最少工作时间段

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-work-sessions-to-finish-the-tasks/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每项任务必须在一个工作时段内完成，求安排全部任务所需的最少时段数。

## 按任务集合保留时段数与末段用时的最优二元组

对每个已完成任务集合保存最少时段数，同样多时段时优先保留末段用时更短的状态。枚举最后加入的任务，能接入末段就继续，否则新开一段。

## 为什么成立

末段占用更少意味着后续能接纳的任务更多。若此前少用一段，即使现在新开一段也不会比此前多一段的方案差，且新段只含本项。故按二元组字典序保留一项即可。

## Python 3 实现

```python
class Solution:
    def minSessions(self, tasks, sessionTime):
        n = len(tasks)
        dp = [(0, 0)] * (1 << n)
        for mask in range(1, 1 << n):
            best = (n + 1, 0)
            bits = mask
            while bits:
                b = bits & -bits
                x = tasks[b.bit_length() - 1]
                count, used = dp[mask ^ b]
                if not count or used + x > sessionTime:
                    cand = count + 1, x
                else:
                    cand = count, used + x
                if cand < best:
                    best = cand
                bits -= b
            dp[mask] = best
        return dp[-1][0]
```

时间为 O(n·2^n)，辅助空间为 O(2^n)。

## 边界与验证

空集不占工作时段。刚好用满时段也能接入，题目保证单项不超限。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
