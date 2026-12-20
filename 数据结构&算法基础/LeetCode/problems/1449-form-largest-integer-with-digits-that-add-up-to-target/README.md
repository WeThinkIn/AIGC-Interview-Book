# 1449. 数位成本和为目标值的最大数字

[力扣中国站原题](https://leetcode.cn/problems/form-largest-integer-with-digits-that-add-up-to-target/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每个非零数字有固定成本，要求总成本恰好等于目标，并得到最大的十进制整数。

## 完全背包求最大位数后从九向一还原

先用完全背包计算每个成本能得到的最大位数。再从大数字开始尝试，若选它仍可凑满剩余最优位数就持续选取。

## 为什么成立

无前导零时更多位一定更大。位数固定后，当前能选的最大数字会使字典序最大。剩余数字的排列不影响成本，因此只需按降序恢复。

## Python 3 实现

```python
class Solution:
    def largestNumber(self, cost, target):
        best = [0] + [-target - 1] * target
        for c in set(cost):
            for i in range(c, target + 1):
                best[i] = max(best[i], best[i - c] + 1)
        if best[target] < 0:
            return "0"
        out = []
        for d in range(9, 0, -1):
            c = cost[d - 1]
            while target >= c and best[target - c] == best[target] - 1:
                out.append(str(d))
                target -= c
        return "".join(out)
```

时间为 O(9T)，T 为目标成本，辅助空间为 O(T)。

## 边界与验证

同成本数字在求长度时只需计算一次，恢复时优先选较大者。恰好凑不出目标时按要求返回零字符串。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 背包问题 · 完全背包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
