# 2136. 全部开花的最早一天

[力扣中国站原题](https://leetcode.cn/problems/earliest-possible-day-of-full-bloom/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每天只能为一粒种子播种，播种完成后各自生长，求所有花开齐的最早日期。

## 生长期从长到短分桶安排播种

把生长期相同的播种用时累加到一桶，从最长生长期开始依次播种。每一桶最后完成播种的日期加上其生长期就是该桶最晚开花日。

## 为什么成立

按完成播种的顺序连续安排每粒种子不会推迟完成日。相邻两粒若短生长期在前，交换后两者的开花日都不会晚于原先后者的开花日，因此可逐步调整为生长期降序。

## Python 3 实现

```python
class Solution:
    def earliestFullBloom(self, plantTime, growTime):
        work = [0] * (max(growTime) + 1)
        for p, g in zip(plantTime, growTime):
            work[g] += p
        spent = finish = 0
        for g in range(len(work) - 1, 0, -1):
            if work[g]:
                spent += work[g]
                finish = max(finish, spent + g)
        return finish
```

时间为 O(n + G)，G 为最长生长期，辅助空间为 O(G)。

## 边界与验证

生长期相同可合并处理。空桶跳过，生长阶段与后续播种可以重叠。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
