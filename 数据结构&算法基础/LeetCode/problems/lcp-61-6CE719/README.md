# LCP 61. 气温变化趋势

[力扣中国站原题](https://leetcode.cn/problems/6CE719/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

求两地连续若干次气温变化趋势相同的最大次数。

## 比较相邻温差的符号

两个差值乘积为正时方向相同，同时为零时都平稳。符合就延长当前连续段，否则从零重新累计。

## 为什么成立

变化趋势只由差值的符号决定。每次不一致都会切断所有跨越当前位置的连续方案，维护相同趋势的最长后缀即可。

## Python 3 实现

```python
class Solution:
    def temperatureTrend(self, temperatureA, temperatureB):
        cur = best = 0
        for i in range(1, len(temperatureA)):
            a = temperatureA[i] - temperatureA[i - 1]
            b = temperatureB[i] - temperatureB[i - 1]
            if a * b > 0 or a == b == 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单独一地气温不变不能算趋势相同。答案是相邻日之间的变化次数，只有一天时为零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
