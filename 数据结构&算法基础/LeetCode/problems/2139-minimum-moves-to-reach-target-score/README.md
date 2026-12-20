# 2139. 得到目标值的最少行动次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-moves-to-reach-target-score/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

从一开始，每次可加一或在限额内翻倍，求到达目标的最少操作数。

## 从目标倒推并尽早消去最低位

逆向遇到奇数先减一，再除以二。每轮消耗一次翻倍额度，额度用尽后直接计算剩余的减一次数。

## 为什么成立

奇数不可能由翻倍得到。偶数如果先减两次再除二，改成先除二再减一次会省一步。若以后不再除二，立即除二也不会比全部使用减一更差。

## Python 3 实现

```python
class Solution:
    def minMoves(self, target, maxDoubles):
        steps = 0
        while target > 1 and maxDoubles:
            steps += 1 + (target & 1)
            target >>= 1
            maxDoubles -= 1
        return steps + target - 1
```

时间为 O(min(log target, maxDoubles) + 1)，辅助空间为 O(1)。

## 边界与验证

目标已经为一时零步即可。没有翻倍额度时只能逐次加一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
