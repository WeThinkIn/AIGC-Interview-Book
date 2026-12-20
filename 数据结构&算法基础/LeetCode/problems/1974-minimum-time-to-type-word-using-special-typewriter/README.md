# 1974. 使用特殊打字机键入单词的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-type-word-using-special-typewriter/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

指针从 a 出发，转动一格和输入一个字符都耗时一秒，求输入整个单词的最少时间。

## 每次在字母环上选择较短转向

先计入所有按键的固定耗时。相邻目标字母的编码差为 d，顺逆方向的较短距离为 d 和 26−d 的较小者。

## 为什么成立

输入当前字符时指针必须位于该字符，后续起点已经确定。每一段独立选择最短路径就能达到所有段耗时的总下界。

## Python 3 实现

```python
class Solution:
    def minTimeToType(self, word):
        last = ord("a")
        ans = len(word)
        for c in word:
            x = ord(c)
            d = abs(x - last)
            ans += min(d, 26 - d)
            last = x
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

连续输入相同字符只需要按键。首位也要计算从 a 出发的移动。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
