# 1753. 移除石子的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-score-from-removing-stones/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每次从两堆非空的不同石子堆各取一颗得到一分，求最高得分。

## 用石子总数与非最大堆总量共同限分

每分消耗两颗石子，而且至少消耗一颗来自另外两堆的石子。分别计算两个上限并取较小值。

## 为什么成立

最大堆足够大时，把其他两堆逐颗与它配对即可。否则每次取最多的两堆，下一步最大堆仍不超过剩余总量的一半向上取整，直至只剩零或一颗。

## Python 3 实现

```python
class Solution:
    def maximumScore(self, a, b, c):
        s = a + b + c
        return min(s // 2, s - max(a, b, c))
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

当最大堆正好等于其余两堆之和时，两个上限一致。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
