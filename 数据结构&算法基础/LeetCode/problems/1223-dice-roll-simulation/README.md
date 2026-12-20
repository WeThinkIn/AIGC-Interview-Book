# 1223. 掷骰子模拟

[力扣中国站原题](https://leetcode.cn/problems/dice-roll-simulation/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

掷六面骰 n 次，每个点数都有连续出现次数的上限，求合法序列数。

## 扣除末尾连续点数超限的序列

先假设所有长度为 i−1 的合法序列都能追加当前点数 f。减去末尾恰好已经连续出现上限次 f 的那些序列。只保留需要回看的历史层。

## 为什么成立

不合法前缀唯一分解为一段不以 f 结束的合法串和规定长度的连续 f。前半段的计数是该长度总数减去以 f 结束的方案数。

## Python 3 实现

```python
class Solution:
    def dieSimulator(self, n, rollMax):
        mod = 10**9 + 7
        size = max(rollMax) + 1
        total = [0] * size
        total[0] = 1
        ends = [[0] * 6 for _ in range(size)]
        for i in range(1, n + 1):
            cur = i % size
            prev = total[(i - 1) % size]
            for f, limit in enumerate(rollMax):
                j = i - limit - 1
                bad = 0 if j < 0 else total[j % size] - ends[j % size][f]
                ends[cur][f] = (prev - bad) % mod
            total[cur] = sum(ends[cur]) % mod
        return total[n % size]
```

时间为 O(6n)，辅助空间为 O(6L)，L 为最大连续上限。

## 边界与验证

空串计一次且不以任何点数结尾。环形数组回看最远一层时只覆盖当前点数已经读完的旧值，总数在整行结束后才覆盖。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
