# 2380. 二进制字符串重新安排顺序需要的时间

[力扣中国站原题](https://leetcode.cn/problems/time-needed-to-rearrange-a-binary-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每秒同时把全部相邻的零一替换成一零，求稳定下来需要多少秒。

## 用前面零的数量和前一个一的完成时刻递推

从左向右统计零的数量。遇到需要移动的一，它的完成时间取左侧零的数量与上一个移动的一完成时间加一两者的较大值。

## 为什么成立

当前一要跨过此前每个零，每秒至多跨一个。同时它不能越过前一个一，要在前一个一到达最终位置后才能完成最后一步。若每步都能移动就用时等于零数，若中途被挡则紧跟前一个一完成，两个下界中较大者可达。

## Python 3 实现

```python
class Solution:
    def secondsToRemoveOccurrences(self, s):
        zeros = seconds = 0
        for c in s:
            if c == "0":
                zeros += 1
            elif zeros:
                seconds = max(seconds + 1, zeros)
        return seconds
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最前面没有零的一不需要移动，也不能增加等待时间。无零或无一时直接得到零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
