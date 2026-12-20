# 1871. 跳跃游戏 VII

[力扣中国站原题](https://leetcode.cn/problems/jump-game-vii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

从字符串的第零位出发，每步向右跳指定范围内的长度且只能落在零上，判断能否到达末位。

## 用滑动窗口维护可达前驱的数量

顺序扫描各落点。维护位置 i−maxJump 到 i−minJump 内已知可达的位置总数。窗口右移时加入一个新位置并删除一个过期位置。

## 为什么成立

某位可达当且仅当它是零，且允许的前驱区间内至少有一个可达点。前驱都严格在左侧，所以扫描到该位置时已有完整信息。

## Python 3 实现

```python
class Solution:
    def canReach(self, s, minJump, maxJump):
        if s[-1] != "0":
            return False
        ok = bytearray(len(s))
        ok[0] = 1
        window = 0
        for i in range(minJump, len(s)):
            window += ok[i - minJump]
            if i > maxJump:
                window -= ok[i - maxJump - 1]
            if s[i] == "0" and window:
                ok[i] = 1
        return bool(ok[-1])
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

最远和最近跳跃距离都允许取等号。滑出窗口的是 i−maxJump−1，不能提前删除刚好够远的位置。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
