# LCR 130. 衣橱整理

[力扣中国站原题](https://leetcode.cn/problems/ji-qi-ren-de-yun-dong-fan-wei-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从左上角只能向右或向下走，且行列下标数位和不得超过上限，求可整理的格子数。

## 逐行合并上方和左方的可达性

在较短维度上维护一行布尔状态。更新当前格时，原位置仍代表上方，左边位置已经更新为本行。若至少一边可达且数位和满足限制，就将本格计入答案。

## 为什么成立

除起点外，每条可行路径最后一步只能来自左边或上边。逐行扫描保证这两种来源都已确定，且每格只计一次。

## Python 3 实现

```python
class Solution:
    def wardrobeFinishing(self, m, n, cnt):
        if n > m:
            m, n = n, m
        digits = [i // 10 + i % 10 for i in range(n)]
        state = [True] + [False] * (n - 1)
        total = 0
        for i in range(m):
            bound = cnt - i // 10 - i % 10
            for j, x in enumerate(digits):
                state[j] = x <= bound and (state[j] or (j > 0 and state[j - 1]))
                total += state[j]
        return total
```

时间为 O(mn)，辅助空间为 O(min(m,n))。

## 边界与验证

题目下标最多为 99，可直接用十位与个位计算数位和。满足数位和条件但被其他格子隔开的点不能计入。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
