# LCP 68. 美观的花束

[力扣中国站原题](https://leetcode.cn/problems/1GxJYY/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

求有多少个非空连续区间满足每种花的数量都不超过给定上限。

## 统计每个右端点的全部合法起点

向右加入一朵花时，只有这个品种可能超限。将左边界向右推进直到重新合法，再把窗口长度加入总数。

## 为什么成立

一旦窗口满足要求，它的所有非空后缀都满足。比当前左边界更早的起点已经使某品种超限，继续延长也无法恢复，因此新增区间数正好等于窗口长度。

## Python 3 实现

```python
class Solution:
    def beautifulBouquet(self, flowers, cnt):
        count = {}
        left = total = 0
        for right, c in enumerate(flowers):
            count[c] = count.get(c, 0) + 1
            while count[c] > cnt:
                x = flowers[left]
                count[x] -= 1
                left += 1
            total += right - left + 1
        return total
```

时间为 期望 O(n)，辅助空间为 O(u)，u 为品种数。

## 边界与验证

若新花在窗口中重复多次，需要循环移除而非只移一次。题目要求返回原始计数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
