# 1189. “气球” 的最大数量

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-balloons/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

用字符串中的字母尽量多次拼出 balloon，每个位置只能使用一次。

## 按目标词中每个字母的消耗量求瓶颈

统计五种必要字母的个数，其中 l 和 o 每次各需两个，其他字母每次一个，按需求相除取整后选择最小值。

## 为什么成立

任一字母的供应量都会限制最终份数。取所有限制的最小值时每种字母都充足，因此总能拼成这么多份。

## Python 3 实现

```python
class Solution:
    def maxNumberOfBalloons(self, text):
        return min(
            text.count("b"),
            text.count("a"),
            text.count("l") // 2,
            text.count("o") // 2,
            text.count("n"),
        )
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

其他字符没有用途。某个必要字母缺失或两次用到的字母不足两个时返回零。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
