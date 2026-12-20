# LCP 01. 猜数字

[力扣中国站原题](https://leetcode.cn/problems/guess-numbers/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

返回三次猜测中命中正确数字的次数。

## 逐轮比对猜测与结果

将同一轮的猜测和答案配对，累加相等判断得到的布尔值。

## 为什么成立

每次相等贡献一，不相等贡献零，求和便是总命中次数。

## Python 3 实现

```python
class Solution:
    def game(self, guess, answer):
        return sum(x == y for x, y in zip(guess, answer))
```

时间为 O(1)，固定三轮，辅助空间为 O(1)。

## 边界与验证

只比较相同位置。两轮数字相同也要分开计数。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
