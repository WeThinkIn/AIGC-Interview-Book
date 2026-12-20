# 1629. 按键持续时间最长的键

[力扣中国站原题](https://leetcode.cn/problems/slowest-key/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

找出单次按下持续时间最长的按键，同时间选字典序最大的字符。

## 按单次持续时间和字母取最大二元组

用当前释放时刻减去上次释放时刻得到本次时长，按时长及字符组成的二元组维护最大值。

## 为什么成立

各次按键首尾相接，两个释放时刻之差正好是按住的时间。二元组在持续时间相同时按字符比较，能自动满足并列规则。

## Python 3 实现

```python
class Solution:
    def slowestKey(self, releaseTimes, keysPressed):
        prev = 0
        best = (0, "")
        for t, c in zip(releaseTimes, keysPressed):
            best = max(best, (t - prev, c))
            prev = t
        return best[1]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第一次按键从零时刻开始。同一字母的不同次按压不能合计。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
