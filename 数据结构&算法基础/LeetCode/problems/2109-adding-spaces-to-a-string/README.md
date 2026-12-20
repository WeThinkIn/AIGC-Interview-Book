# 2109. 向字符串添加空格

[力扣中国站原题](https://leetcode.cn/problems/adding-spaces-to-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

在原字符串的一组递增下标之前分别加入空格。

## 按原串坐标拆分片段后一次连接

把每个指定下标作为新片段的起点，顺序收集上一片段，再补上最后的尾串，用一个空格连接所有片段。

## 为什么成立

每个指定位置对应且只对应相邻两段间的一个分隔符。始终从原串切片，之前插入的空格不会影响后续下标。

## Python 3 实现

```python
class Solution:
    def addSpaces(self, s, spaces):
        parts = []
        prev = 0
        for i in spaces:
            parts.append(s[prev:i])
            prev = i
        parts.append(s[prev:])
        return " ".join(parts)
```

时间为 O(n+m)，m 为插入次数，辅助空间为 O(n+m)。

## 边界与验证

在下标零前插入时，首段为空，连接结果会正确保留开头空格。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
