# 1434. 每个人戴不同帽子的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-wear-different-hats-to-each-other/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

让每人获得一顶喜欢且不与他人重复的帽子，统计不同分配方案数。

## 按帽子编号枚举并压缩已分配人群

将喜欢同一顶帽子的人编码成位集。按帽子更新已分配人员集合，保留不用该帽子的计数，再枚举它对应的唯一佩戴者。

## 为什么成立

每种方案按当前帽子是否使用和归属谁唯一分类。移掉某人的集合编号总是更小，倒序更新可保证转移来自上一轮，因此同一顶帽子不会重复使用。

## Python 3 实现

```python
class Solution:
    def numberWays(self, hats):
        mod = 1000000007
        eligible = [0] * 41
        for i, row in enumerate(hats):
            for h in row:
                eligible[h] |= 1 << i
        full = (1 << len(hats)) - 1
        dp = [0] * (full + 1)
        dp[0] = 1
        for group in eligible:
            if not group:
                continue
            for mask in range(full, 0, -1):
                options = group & mask
                total = dp[mask]
                while options:
                    low = options & -options
                    total += dp[mask ^ low]
                    options -= low
                dp[mask] = total % mod
        return dp[-1]
```

时间为 O(40n·2ⁿ)，辅助空间为 O(2ⁿ+40)。

## 边界与验证

无人喜欢的帽子可直接跳过。目标是所有人都被覆盖，不要求用完所有帽子。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
