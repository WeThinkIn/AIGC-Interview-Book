# 2266. 统计打字方案数

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-texts/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

连续按同一个电话键可以打出不同字母，求给定按键序列能解读成多少条消息。

## 滚动维护同一数字段内最近四种前缀计数

按最后一个字母用了几次按键分类，普通键加上最近三个前缀计数，七和九再加第四个。换键时清空较早的三个状态，保留已有整段的方案数。

## 为什么成立

最后一个字母只能由同键的连续后缀构成，每种长度都唯一确定该字母和此前的独立前缀。换键时清零越过段边界的状态，就不会把不同数字合成一个字母。

## Python 3 实现

```python
class Solution:
    def countTexts(self, pressedKeys):
        mod = 1000000007
        prev = ""
        a, b, c, d = 0, 0, 0, 1
        for ch in pressedKeys:
            if ch != prev:
                a = b = c = 0
                prev = ch
            ways = b + c + d
            if ch in "79":
                ways += a
            a, b, c, d = b, c, d, ways % mod
        return d
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空前缀计为一种方案，每步都取模。只有七和九允许连续按四次表示一个字母。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
