# 1770. 执行乘法运算的最大分数

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-from-performing-multiplication-operations/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每轮从数组两端任选一个数与本轮乘数相乘，求全部轮次的最大总分。

## 按已取左端元素数压缩两端取数状态

从最后一轮倒推。已完成 i 次且从左取了 left 个时，右端已取 i−left 个。比较取左或取右所得分数加后续最优值。

## 为什么成立

轮数和左取数量唯一确定剩余区间。左取时下一状态的左取数多一，右取时保持不变。按左取数递增更新可在覆盖之前读完两个旧状态。

## Python 3 实现

```python
class Solution:
    def maximumScore(self, nums, multipliers):
        m = len(multipliers)
        dp = [0] * (m + 1)
        for i in range(m - 1, -1, -1):
            x = multipliers[i]
            for left in range(i + 1):
                dp[left] = max(
                    x * nums[left] + dp[left + 1], x * nums[left - i - 1] + dp[left]
                )
        return dp[0]
```

时间为 O(m²)，m 为乘数个数，辅助空间为 O(m)。

## 边界与验证

所有轮次必须执行，即使两种选择的分数都为负也不能跳过。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
