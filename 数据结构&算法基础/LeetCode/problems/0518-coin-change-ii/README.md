# 518. 零钱兑换 II

[力扣中国站原题](https://leetcode.cn/problems/coin-change-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/coin-change-ii/submissions/764161012/)已核对 32/32 个用例。运行时间 119 ms，击败 **100.00%**，内存 19.1 MB，击败 97.67%。 [查看同语言对比](../../官方判题.md)

统计不限数量的硬币凑出目标金额的组合数。

## 按面额逐层加入组合

按面额遍历，每种面额从小到大更新可凑金额的方案数。新加入的组合都可从少用一枚当前硬币的组合扩展。

## 为什么成立

凑出某个金额的方案分为不用当前硬币和至少用一枚两类，后者去掉一枚后正好对应更新过的较小金额。按固定面额顺序引入不会计算排列。

## Python 3 实现

```python
class Solution:
    def change(self, amount, coins):
        ways = [1] + [0] * amount
        for c in coins:
            for total in range(c, amount + 1):
                ways[total] += ways[total - c]
        return ways[amount]
```

时间为 O(mA)，m 为面额数，A 为目标金额，辅助空间为 O(A)。

## 对照实现 · 按可用面额的最大公约数缩小背包

先过滤金额以上的面额。若其余面额的公约数整除目标，就把面额和目标同时除以它，再从只用最小面额能组成的金额开始计数。

等比缩小面额不会改变任一种硬币的选取次数。按面额逐层、按金额递增更新，取用当前面额的组合只从同层更小金额转移，因此每种组合只计算一次。

时间为 O(n log n+nA/g)，A 为金额，g 为有效面额最大公约数，辅助空间为 O(n+A/g)。目标为零有一个空组合。没有可用面额或公约数不整除目标时没有解。

```python
from math import gcd


class Solution:
    def change(self, amount, coins):
        if not amount:
            return 1
        valid = [v for v in coins if v <= amount]
        if not valid:
            return 0
        g = gcd(*valid)
        if amount % g:
            return 0
        amount //= g
        values = sorted(x // g for x in valid)
        ways = [0] * (amount + 1)
        for x in range(0, amount + 1, values[0]):
            ways[x] = 1
        for v in values[1:]:
            for x in range(v, amount + 1):
                ways[x] += ways[x - v]
        return ways[-1]
```

## 边界与验证

金额为零有一种空组合。金额倒序更新会将同种硬币限制为一枚。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 背包问题 · 完全背包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
