# LCP 55. 采集果实

[力扣中国站原题](https://leetcode.cn/problems/PTXy4P/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每次采集有数量上限，交完一批后余量清空，求完成全部批次的最短时间。

## 每批独立计算最少采集次数

将每批数量除以单次上限并向上取整，乘以对应种类每次所需时间，再将各批耗时相加。

## 为什么成立

每批需要的次数不能低于数量与上限之比的上取整。先按最大量采集，最后补足余量即可达到下界，且各批之间不能共用一次采集。

## Python 3 实现

```python
class Solution:
    def getMinimumTime(self, time, fruits, limit):
        return sum(time[kind] * ((qty + limit - 1) // limit) for kind, qty in fruits)
```

时间为 O(q)，q 为批次数，辅助空间为 O(1)。

## 边界与验证

相邻批次即使品种相同，也要分别向上取整。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
