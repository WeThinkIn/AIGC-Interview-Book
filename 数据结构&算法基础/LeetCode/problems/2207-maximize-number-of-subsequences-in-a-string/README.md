# 2207. 字符串中最多数目的子序列

[力扣中国站原题](https://leetcode.cn/problems/maximize-number-of-subsequences-in-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

只允许插入模式串中的一个字符，求长度为二的模式串作为子序列最多能出现多少次。

## 统计原有子序列后比较首尾插入收益

扫描原串，用已经出现的首字符数量累计所有原有匹配。把首字符放在开头可新增所有尾字符对应的匹配，反之把尾字符放在末尾，取收益较大的一种。

## 为什么成立

已有配对不会因插入消失。新增配对必须使用新字符，另一端只能是对应字符的一次出现，放在相应端点就能一次用上所有可能的另一端。

## Python 3 实现

```python
class Solution:
    def maximumSubsequenceCount(self, text, pattern):
        a, b = pattern
        count = total = 0
        for c in text:
            if c == b:
                total += count
            if c == a:
                count += 1
        return total + max(count, text.count(b))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

模式的两个字符相同时先结算再计数，避免让同一处字符和自己配对。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
