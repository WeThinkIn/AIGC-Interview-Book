# LCP 43. 十字路口的交通

[力扣中国站原题](https://leetcode.cn/problems/Y1VbOX/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

有四条按固定顺序排队的车道，允许路线互不冲突的队首车辆同时通过，求清空所有队列的最短时间。

## 把四条车道各已放行的车数作为状态

顺时针给每个方向的入口与出口各一个编号。把路线看成连接两个端点的弦，若出口相同或两对端点交错就不能并行。预先为每种末车组合列出合法子集，再从四条已处理前缀的最后一秒倒推。

## 为什么成立

对任一前缀状态，最后一秒放行的车必为各选中前缀的最后一辆，移除后得到更小的合法状态。反过来，任一合法子集都能作为最后一秒接在对应最优前缀之后。枚举所有子集即可取到最小值。

## Python 3 实现

```python
from itertools import product


class Solution:
    def trafficCommand(self, directions):
        sizes = [len(lane) + 1 for lane in directions]
        a, b, c, d = sizes
        stride = (b * c * d, c * d, d, 1)
        lanes = [[-1] + ["ESWN".index(x) for x in line] for line in directions]
        steps = {}
        for tails in product(*(set(line) for line in lanes)):
            selections = [(0, ())]
            for origin, target in enumerate(tails):
                if target == -1:
                    continue
                lo, hi = sorted((2 * origin, 2 * target + 1))
                selections += [
                    (delta + stride[origin], paths + ((lo, hi),))
                    for delta, paths in selections
                    if all(
                        lo not in (x, y)
                        and hi not in (x, y)
                        and (lo < x < hi) == (lo < y < hi)
                        for x, y in paths
                    )
                ]
            steps[tails] = [offset for offset, _ in selections[1:]]
        # 四个前缀长度对应一维数组中的一个下标。
        dp = bytearray(a * b * c * d)
        for i, tails in enumerate(product(*lanes)):
            if i:
                best = 255
                for delta in steps[tails]:
                    value = dp[i - delta]
                    if value < best:
                        best = value
                dp[i] = best + 1
        return dp[-1]
```

时间为 O(16·∏(nᵢ+1))，辅助空间为 O(∏(nᵢ+1))。

## 边界与验证

入口与出口在路口周围交替出现。同一方向的一进一出可以并行，两个方向争用同一个出口则不行。空车道也要保留长度为零的状态。

本地通过 2 组公开输入和 311 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
