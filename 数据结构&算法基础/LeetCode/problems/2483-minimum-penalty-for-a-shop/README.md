# 2483. 商店的最少代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-penalty-for-a-shop/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

营业无人或关门后有客都会产生代价，求总损失最小且最早的关门时刻。

## 逐小时累计延迟关门所节省的代价

把零点关门作为基准。关门时间后移一小时，若这一小时有顾客就节省一分，否则多花一分。记录累计节省分数第一次达到各个新高的时刻。

## 为什么成立

每次改变关门时间只改变一个时段的状态，节省量与真实总损失之和恒为初始损失。最大节省对应最小代价，只在严格改善时更新即可保留最早时刻。

## Python 3 实现

```python
class Solution:
    def bestClosingTime(self, customers):
        best = score = hour = 0
        for t, c in enumerate(customers, 1):
            score += 1 if c == "Y" else -1
            if score > best:
                best = score
                hour = t
        return hour
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

零点关门和全部时段营业均为合法方案，扫描必须包含两端。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
