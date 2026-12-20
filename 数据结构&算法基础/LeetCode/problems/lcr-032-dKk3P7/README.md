# LCR 032. 有效的字母异位词

[力扣中国站原题](https://leetcode.cn/problems/dKk3P7/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断两个字符串能否通过改变排列顺序互相得到。

## 先排除原序相同，再核对字符频数

先排除长度不同和原字符串完全相同的情况，再比较两份字符频数表。

## 为什么成立

变换排列不会改变任何字符的次数，反过来只要次数相同就能按目标顺序排列。额外的不等条件排除完全相同的字符串。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def isAnagram(self, s, t):
        return len(s) == len(t) and s != t and Counter(s) == Counter(t)
```

时间为 期望 O(n)，辅助空间为 O(σ)。

## 边界与验证

LCR 032 要求顺序不同。字典计数支持 Unicode，σ 是不同字符数量。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
