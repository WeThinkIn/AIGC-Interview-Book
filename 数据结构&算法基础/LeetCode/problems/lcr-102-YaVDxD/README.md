# LCR 102. 目标和

[力扣中国站原题](https://leetcode.cn/problems/YaVDxD/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

为每个数独立选择正号或负号，统计能得到目标和的方案数。

## 把正负号分配转成较小一侧的子集计数

总和减去目标绝对值再除以二，就是较小一组的数值和 G。若差值为负或为奇数则无解。用倒序背包统计子集和。

## 为什么成立

目标非负时统计负号组，目标为负时统计正号组。组内下标一旦确定，其他下标的符号随之确定。

## Python 3 实现

```python
class Solution:
    def findTargetSumWays(self, nums, target):
        rest = sum(nums) - abs(target)
        if rest < 0 or rest % 2:
            return 0
        goal = rest // 2
        dp = [1] + [0] * goal
        for x in nums:
            for j in range(goal, x - 1, -1):
                dp[j] += dp[j - x]
        return dp[-1]
```

时间为 O(n(G+1))，辅助空间为 O(G+1)。

## 边界与验证

相同数值位于不同下标时分别计数，零也有两种符号。遇到零时原有计数应翻倍。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
