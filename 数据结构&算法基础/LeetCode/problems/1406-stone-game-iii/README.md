# 1406. 石子游戏 III

[力扣中国站原题](https://leetcode.cn/problems/stone-game-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

两人轮流从前方取一到三块石子，双方都追求最高得分，判断胜者或平局。

## 从后向前维护当前玩家的最优分差

令后缀状态表示当前玩家最终能领先的分数。枚举拿一、二、三块的得分，减去剩余后缀中对手的最优分差。

## 为什么成立

一轮结束后双方角色交换，对手的优势对当前玩家恰好取负。取所有合法选择的最大值就是当前玩家能保证的最优分差。

## Python 3 实现

```python
class Solution:
    def stoneGameIII(self, stoneValue):
        n = len(stoneValue)
        a = b = c = 0
        for i in range(n - 1, -1, -1):
            total = stoneValue[i]
            best = total - a
            if i + 1 < n:
                total += stoneValue[i + 1]
                best = max(best, total - b)
            if i + 2 < n:
                total += stoneValue[i + 2]
                best = max(best, total - c)
            a, b, c = best, a, b
        return "Alice" if a > 0 else "Bob" if a < 0 else "Tie"
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

即使分值全为负也不能跳过回合。到达数组尾部时只考虑实际剩余的块数。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

极小化极大 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
