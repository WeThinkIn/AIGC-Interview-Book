# 2383. 赢得比赛需要的最少训练时长

[力扣中国站原题](https://leetcode.cn/problems/minimum-hours-of-training-to-win-a-competition/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

必须依次战胜所有对手，精力会扣除而经验会增加，战前两项都必须严格超过对手，求赛前最少训练时长。

## 精力一次补足，经验按严格门槛累加缺口

精力训练补到所有消耗之和加一。逐个检查经验，出现不足时把所需增量计入赛前训练，再把击败对方得到的经验加上。

## 为什么成立

精力始终递减，最后仍为正就是各轮都能过关的充要条件。经验在每场前等于初值、训练量与此前奖励之和，遇到缺口时增加的部分是所有方案都必须补足的最低增量。

## Python 3 实现

```python
class Solution:
    def minNumberOfHours(self, initialEnergy, initialExperience, energy, experience):
        hours = max(0, sum(energy) + 1 - initialEnergy)
        current = initialExperience
        for x in experience:
            if current <= x:
                hours += x + 1 - current
                current = x + 1
            current += x
        return hours
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

双方属性相等仍然不能获胜。逐轮计算的经验增量可以全部提前到赛前训练。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
