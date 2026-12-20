# 1688. 比赛中的配对次数

[力扣中国站原题](https://leetcode.cn/problems/count-of-matches-in-tournament/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

在单败淘汰赛中计算从 n 支队伍决出冠军的比赛总场数。

## 按每场比赛淘汰一队计数

直接从初始队伍数减去最终保留的一支队伍。

## 为什么成立

任何一场实际进行的比赛都会淘汰恰好一支队伍。轮空不淘汰队伍，淘汰总数必是 n−1，与轮次安排无关。

## Python 3 实现

```python
class Solution:
    def numberOfMatches(self, n):
        return n - 1
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

只有一支队伍时已经决出冠军，不需要比赛。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
