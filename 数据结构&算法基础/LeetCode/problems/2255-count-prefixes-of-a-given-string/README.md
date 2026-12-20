# 2255. 统计是给定字符串前缀的字符串数目

[力扣中国站原题](https://leetcode.cn/problems/count-prefixes-of-a-given-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

统计列表中有多少个单词是指定字符串的前缀。

## 逐词比较目标串前缀

依次调用字符串的前缀判断，把每次命中记为一并求和。

## 为什么成立

前缀判断同时检查长度和对应位置的字符是否相等，与题目定义一致。每个列表位置都独立参与求和。

## Python 3 实现

```python
class Solution:
    def countPrefixes(self, words, s):
        return sum(s.startswith(w) for w in words)
```

时间为 O(L)，L 为所有候选词总长，辅助空间为 O(1)。

## 边界与验证

重复的词需要重复计数。比目标串长的词会自然判为不匹配。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
