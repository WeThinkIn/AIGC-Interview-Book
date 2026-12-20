# 1124. 表现良好的最长时间段

[力扣中国站原题](https://leetcode.cn/problems/longest-well-performing-interval/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

把工作时间超过八小时的天视为劳累日，求劳累日严格多于其余日的最长连续区间。

## 用前缀差找最早的低一分位置

劳累日记一分，其他日记负一分。当前累计为正时整个前缀都合格，否则查询历史中最早到达当前分数减一的位置。

## 为什么成立

非正前缀要取得正的区间差，必须从此前一个更低的分数开始。每步只下降或上升一分，首次到达更低分前必先到达恰好低一分的位置。

## Python 3 实现

```python
class Solution:
    def longestWPI(self, hours):
        score = best = 0
        first = {}
        for i, h in enumerate(hours):
            score += 1 if h > 8 else -1
            if score > 0:
                best = i + 1
            elif score - 1 in first:
                best = max(best, i - first[score - 1])
            first.setdefault(score, i)
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

恰好八小时计作非劳累日。每个分数只记录首次出现的下标，保证区间最长。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
