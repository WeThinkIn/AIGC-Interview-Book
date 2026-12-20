# 1701. 平均等待时间

[力扣中国站原题](https://leetcode.cn/problems/average-waiting-time/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

按顾客到达顺序由一名厨师依次做餐，计算从到店到拿餐的平均时长。

## 逐位顾客推进厨师的空闲时刻

上一份餐完成时刻与当前顾客到达时刻取较大值，作为本次开工时刻。加上制作时间后扣除到达时刻，累加等待时长。

## 为什么成立

厨师必须同时满足顾客已到和前一份已做完两项条件，二者较晚时就是能开始的最早时刻。按顺序递推便得到每人的实际完成时刻。

## Python 3 实现

```python
class Solution:
    def averageWaitingTime(self, customers):
        end = total = 0
        for arrival, duration in customers:
            end = max(end, arrival) + duration
            total += end - arrival
        return total / len(customers)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相同到达时刻仍按原顺序服务。空闲期间不应计入后续顾客的等待时间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
