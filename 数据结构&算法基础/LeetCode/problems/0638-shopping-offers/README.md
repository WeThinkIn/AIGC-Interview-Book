# 638. 大礼包

[力扣中国站原题](https://leetcode.cn/problems/shopping-offers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/shopping-offers/submissions/764150461/)已核对 67/67 个用例。运行时间 23 ms，击败 **25.45%**，内存 19.5 MB，击败 56.36%。 [查看同语言对比](../../官方判题.md)

允许重复购买礼包但不能超买，求恰好满足需求的最低价格。

## 按剩余需求记忆化，并删去无优惠礼包

去掉一开始就装不下以及不比单买便宜的礼包。每种剩余需求先用全按单价购买作为上界，再尝试扣减每个可用礼包。

## 为什么成立

最优购买要么全部单买，要么可以先买其中任一礼包。扣掉该礼包后其余选择只和剩余数量有关，按状态取最小值便能覆盖最优方案。

## Python 3 实现

```python
from functools import cache


class Solution:
    def shoppingOffers(self, price, special, needs):
        bundles = []
        for offer in special:
            q = offer[:-1]
            if (
                all(x <= y for x, y in zip(q, needs))
                and sum(x * p for x, p in zip(q, price)) > offer[-1]
            ):
                bundles.append((q, offer[-1]))

        @cache
        def cost(rem):
            ans = sum(x * p for x, p in zip(rem, price))
            for q, fee in bundles:
                if all(x <= y for x, y in zip(q, rem)):
                    nxt = tuple(y - x for x, y in zip(q, rem))
                    ans = min(ans, fee + cost(nxt))
            return ans

        return cost(tuple(needs))
```

时间为 O(Smn)，S 为可达需求状态数，m 为礼包数，n 为种类数，辅助空间为 O((S+m)n)。

## 边界与验证

总需求为零时直接花零元。每个礼包至少含有一件商品，递归不会回到同一个状态。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
