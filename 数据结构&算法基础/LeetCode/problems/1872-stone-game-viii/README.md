# 1872. 石子游戏 VIII

[力扣中国站原题](https://leetcode.cn/problems/stone-game-viii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每次合并至少两块前缀石子，获得前缀和并把它放回最左端，双方最优时求先手净胜分。

## 倒序合并所有可能的首次取石位置

合并过的石子总对应原数组的某个前缀。倒序考察可以合并到的最早位置，比较继续选更长前缀和现在取当前前缀减去对手后续净胜分。

## 为什么成立

任意一步的收益都是某个原始前缀和，下次选取的前缀必须更长。后缀中的最佳净胜分既代表本轮跳过当前位置的最优值，也代表当前取走后对手的最优值，因此只需保留一个状态。

## Python 3 实现

```python
class Solution:
    def stoneGameVIII(self, stones):
        prefix = best = sum(stones)
        for i in range(len(stones) - 1, 1, -1):
            prefix -= stones[i]
            best = max(best, prefix - best)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只剩两块时只能一次全取。分数可为负，初值必须为全取的得分。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

极小化极大 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
