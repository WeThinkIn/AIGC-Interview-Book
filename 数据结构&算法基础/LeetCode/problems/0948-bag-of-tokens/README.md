# 948. 令牌放置

[力扣中国站原题](https://leetcode.cn/problems/bag-of-tokens/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每张令牌可消耗能量换一分，或消耗一分换取能量，求最高得分。

## 用最小令牌换分，必要时用最大令牌回补能量

令牌按代价排序。能买就买最便宜的，否则仅在仍有更便宜的令牌可买时卖出最贵的一张。

## 为什么成立

相同得分下，买最便宜的或卖最贵的都能留下最多能量。卖出时至少还剩一张代价不超过卖出收益的牌，下一轮必能补回这一分，因此结束时分数不低于此前峰值。

## Python 3 实现

```python
class Solution:
    def bagOfTokensScore(self, tokens, power):
        tokens.sort()
        i, j = 0, len(tokens) - 1
        score = 0
        while i <= j:
            if tokens[i] <= power:
                power -= tokens[i]
                score += 1
                i += 1
            elif score and i < j:
                power += tokens[j]
                score -= 1
                j -= 1
            else:
                break
        return score
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

只有一张且买不起时不应卖出。空数组返回零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
