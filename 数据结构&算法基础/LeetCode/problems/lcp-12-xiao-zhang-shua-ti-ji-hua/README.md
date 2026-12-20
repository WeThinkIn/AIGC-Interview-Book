# LCP 12. 小张刷题计划

[力扣中国站原题](https://leetcode.cn/problems/xiao-zhang-shua-ti-ji-hua/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

按固定顺序将题目分到不超过 m 天，每天可以免去一道题的耗时，最小化最忙一天的实际耗时。

## 二分每日上限，贪心延长当天的题目区间

固定一天的题目后，免去最耗时的那道最划算。二分每天允许的时间上限，扫描时把当前最大耗时暂时排除。实际耗时超过上限就从刚才的题目开启新的一天。

## 为什么成立

在固定上限下，越长的首段给后面留下的任务越少。将其他可行方案的首段延长到贪心边界，只会从后续区间移走任务，后续所需时间不会增加。因而贪心得到最少天数。S 是总耗时。

## Python 3 实现

```python
class Solution:
    def minTime(self, time, m):
        if m >= len(time):
            return 0
        lo, hi = 0, sum(time) - max(time)
        while lo < hi:
            bound = (lo + hi) // 2
            used, free, days = 0, 0, 1
            for current in time:
                x = current
                if x > free:
                    x, free = free, x
                used += x
                if used > bound:
                    days += 1
                    if days > m:
                        break
                    used, free = 0, current
            if days > m:
                lo = bound + 1
            else:
                hi = bound
        return lo
```

时间为 O(n log(S+1))，辅助空间为 O(1)。

## 边界与验证

分日时必须把当前题原本的耗时带到下一天。若天数足够每题单独占一天，答案就是零。

本地通过 2 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
