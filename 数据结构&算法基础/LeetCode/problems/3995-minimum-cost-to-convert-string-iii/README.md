# 3995. 转换字符串的最小成本 III

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-convert-string-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

给定带通配符的等长替换规则，每个位置最多使用一次，求从源字符串变为目标字符串的最小代价。

## 按目标片段索引规则，求已完成前缀的最小代价

以已经完成的前缀长度作为状态。下一字符本来就相同则可免费跳过。还可以枚举替换长度，先按目标子串找出可能规则，再核对原串中所有固定字符，并计入通配符附加代价。

## 为什么成立

位置不能重复使用，每条被选规则的输出必须直接等于目标对应段，且输入仍是原串对应段。因此每个方案都能从左到右分解成未修改字符与互不重叠的规则段。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def minCost(self, source, target, rules, costs):
        if len(source) != len(target):
            return -1
        options = defaultdict(list)
        for (pattern, replacement), cost in zip(rules, costs):
            checks = [(i, c) for i, c in enumerate(pattern) if c != "*"]
            options[replacement].append((cost + pattern.count("*"), checks))
        widths = sorted({len(rep) for rep in options})
        n = len(source)
        inf = 10**20
        dp = [inf] * (n + 1)
        dp[0] = 0
        for i in range(n):
            if dp[i] == inf:
                continue
            if source[i] == target[i] and dp[i] < dp[i + 1]:
                dp[i + 1] = dp[i]
            for width in widths:
                j = i + width
                if j > n:
                    break
                for cost, checks in options.get(target[i:j], ()):
                    if dp[i] + cost < dp[j] and all(
                        source[i + p] == c for p, c in checks
                    ):
                        dp[j] = dp[i] + cost
        return dp[n] if dp[n] != inf else -1
```

时间为 O(n(L²+RL)) 上界，辅助空间为 O(n+RL)。

## 边界与验证

即使当前位置两个字符相同，也不能跳过以它开头的规则。等长替换无法改变总串长。R 为规则数，L 为最大规则长度。

本地通过 4 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
