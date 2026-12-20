# 1686. 石子游戏 VI

[力扣中国站原题](https://leetcode.cn/problems/stone-game-vi/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

两人按不同的价值表轮流取石，双方都按最优策略行动，求胜负结果。

## 按双方估值之和排序再交替取石

把所有石子按双方估值之和降序排列。偶数轮累加先手自己的价值，奇数轮扣去后手的价值，最后看差值符号。

## 为什么成立

可以先假定所有石子归后手，此时分差是后手总估值的相反数。每当先手拿到一块，分差就增加该石子的双方估值之和。问题因而变成双方围绕同一个权重表轮流争夺最大值。

## Python 3 实现

```python
class Solution:
    def stoneGameVI(self, aliceValues, bobValues):
        order = sorted(
            range(len(aliceValues)),
            key=lambda i: aliceValues[i] + bobValues[i],
            reverse=True,
        )
        diff = sum(
            aliceValues[i] if j % 2 == 0 else -bobValues[i] for j, i in enumerate(order)
        )
        return (diff > 0) - (diff < 0)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

权重相等的石子任意排列都不改变最终分差。平局返回零，后手胜出返回负一。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 极小化极大 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
