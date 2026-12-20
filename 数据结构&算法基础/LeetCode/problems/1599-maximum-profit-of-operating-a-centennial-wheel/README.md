# 1599. 经营摩天轮的最大利润

[力扣中国站原题](https://leetcode.cn/problems/maximum-profit-of-operating-a-centennial-wheel/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

每轮最多有四人上摩天轮，求累计利润为正且达到最大时的最早运行轮数。

## 按轮模拟到客并合并末尾满载轮次

逐轮加入新顾客，按容量上车并累计利润。最后一批到达后，将剩余满载轮次一次结算，再检查尾轮是否仍能提高利润。

## 为什么成立

若满载也无法盈利，任意组合都无法盈利。否则满载轮次的利润严格为正，连续满载段内最大值只可能出现在末轮。逐轮比较前缀利润即可找出全局最佳停机时刻。

## Python 3 实现

```python
class Solution:
    def minOperationsMaxProfit(self, customers, boardingCost, runningCost):
        if 4 * boardingCost <= runningCost:
            return -1
        waiting = profit = best = 0
        answer = -1
        for turn, x in enumerate(customers, 1):
            waiting += x
            ride = min(4, waiting)
            waiting -= ride
            profit += ride * boardingCost - runningCost
            if profit > best:
                best, answer = profit, turn
        full, rest = divmod(waiting, 4)
        turn = len(customers) + full
        profit += full * (4 * boardingCost - runningCost)
        if profit > best:
            best, answer = profit, turn
        if profit + rest * boardingCost - runningCost > best:
            answer = turn + 1
        return answer
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

利润相等时保留更早轮次。没有正利润时返回负一，末尾人数不满四人也要比较净收益。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
