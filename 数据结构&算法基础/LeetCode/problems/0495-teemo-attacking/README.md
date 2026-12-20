# 495. 提莫攻击

[力扣中国站原题](https://leetcode.cn/problems/teemo-attacking/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/teemo-attacking/submissions/764160657/)已核对 40/40 个用例。运行时间 9 ms，击败 **89.43%**，内存 20.3 MB，击败 99.59%。 [查看同语言对比](../../官方判题.md)

给定按时间排列、持续时长相同的若干效果区间，求至少一个效果生效的总时长。

## 由相邻起点间隔累计时间区间并集

每个起点只计算到本次效果结束或下次开始之中较早的位置。对末尾区间直接加上完整持续时间。

## 为什么成立

所有区间等长，较晚开始的区间也较晚结束。若发生重叠，把重叠部分留给下一段计数，就能将并集划分为互不重叠的连续部分。

## Python 3 实现

```python
class Solution:
    def findPoisonedDuration(self, timeSeries, duration):
        if not timeSeries or duration == 0:
            return 0
        return duration + sum(
            min(duration, timeSeries[i] - timeSeries[i - 1])
            for i in range(1, len(timeSeries))
        )
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 把每次中毒视为半开区间，只累加新增尾部

记录此前覆盖到的结束时刻。每次攻击形成一个固定长度的半开区间，只把超过旧终点且不早于当前起点的部分加入答案。

攻击起点非递减且持续时间相同，新结束时刻也不会回退。与旧区间重合时旧终点以前的部分已计入，没有重合时整段都是新增时间。

时间为 O(n)，辅助空间为 O(1)。同一时刻的重复攻击不会重复计数，持续时间为零时结果也为零。

```python
class Solution:
    def findPoisonedDuration(self, timeSeries, duration):
        if not timeSeries:
            return 0
        end = timeSeries[0]
        total = 0
        for start in timeSeries:
            next_end = start + duration
            total += next_end - (start if start > end else end)
            end = next_end
        return total
```

## 边界与验证

两个起点相同时前一段贡献为零。持续时间为零时总时长也为零。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
