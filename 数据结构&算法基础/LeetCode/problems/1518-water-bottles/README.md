# 1518. 换水问题

[力扣中国站原题](https://leetcode.cn/problems/water-bottles/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

喝完现有饮料后可以用一定数量的空瓶换新饮料，求最多能喝多少瓶。

## 按每次兑换净消耗的空瓶数计算

每兑换并喝完一瓶，手上的空瓶总量净减少兑换数减一。最后至少要剩一个空瓶。

## 为什么成立

若已经兑换 t 次，空瓶量就是初始瓶数减 t 倍净消耗。下一次能执行恰好等价于再扣一份净消耗后仍至少剩一瓶，因此可直接整除求次数。

## Python 3 实现

```python
class Solution:
    def numWaterBottles(self, numBottles, numExchange):
        return numBottles + (numBottles - 1) // (numExchange - 1)
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

空瓶数刚好等于兑换要求时仍能再换一次。兑换数至少为二。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
