# 2585. 获得分数的方法数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-earn-points/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每类题数量有限，同类题不可区分，统计恰好达到目标分的做法数。

## 按分值步长求有限窗口和

加入一类题时，新状态等于旧状态按单题分值等距取样的窗口和。先倒序减去超出可选数量的旧项，再正序按步长累加。

## 为什么成立

相邻两个同余分数的窗口只差一个进入项和一个离开项。先倒序保证离开项来自旧数组，正序累加后恰留下从零题到允许数量的全部选择。

## Python 3 实现

```python
class Solution:
    def waysToReachTarget(self, target, types):
        mod = 1000000007
        dp = [1] + [0] * target
        for count, mark in types:
            span = (count + 1) * mark
            for s in range(target, span - 1, -1):
                dp[s] -= dp[s - span]
            for s in range(mark, target + 1):
                dp[s] = (dp[s] + dp[s - mark]) % mod
        return dp[target]
```

时间为 O(nT)，T 为目标分数，辅助空间为 O(T)。

## 边界与验证

初始只有零分有一种做法。单题分数大于目标时两次循环都为空。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 背包问题 · 多重背包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
