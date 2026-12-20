# LCP 78. 城墙防线

[力扣中国站原题](https://leetcode.cn/problems/Nsibyl/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

若干有序且互不重叠的区间同时扩张相同长度，允许向两侧分配，求保持不重叠的最大整数扩张量。

## 二分统一扩张长度，向左优先消耗间隙

最外两段可向外扩张。检查一个候选长度时，从左到右为内部区间尽量使用左侧剩余空间，只把缺口放到右侧间隙。

## 为什么成立

当前区间左侧间隙不会再被后续区间使用，优先使用它总能给右边留下最多空间。若这样仍无法安排，就不存在其他可行分配。较小长度必然也可行，故能二分。

## Python 3 实现

```python
class Solution:
    def rampartDefensiveLine(self, rampart):
        gaps = [rampart[i][0] - rampart[i - 1][1] for i in range(1, len(rampart))]
        lo, hi = 0, sum(gaps) // (len(rampart) - 2)
        while lo < hi:
            t = (lo + hi + 1) // 2
            free = gaps[0]
            for i in range(1, len(gaps)):
                free = gaps[i] - max(0, t - free)
                if free < 0:
                    break
            if free < 0:
                hi = t - 1
            else:
                lo = t
        return lo
```

时间为 O(n log(G+2))，G 为间隙总长，辅助空间为 O(n)。

## 边界与验证

上界由全部空隙长度除以内部区间数得到。两个区间刚好接触时仍然合法。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
