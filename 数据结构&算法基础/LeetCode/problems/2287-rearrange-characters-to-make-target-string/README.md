# 2287. 重排字符形成目标字符串

[力扣中国站原题](https://leetcode.cn/problems/rearrange-characters-to-make-target-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

重排原串中的字符，求最多可以拼出多少个互不共用字符的目标串。

## 取所有必需字母可供份数的最小值

分别统计原串和目标串每种字符的数量，把可用量除以每份所需量，取所有必需字符对应的最小整商。

## 为什么成立

每种必需字母都独立限制了可生成的份数，任何方案都不能超过最小上界。按这一份数取用每种字母又都不会超量，因此可以同时达到。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def rearrangeCharacters(self, s, target):
        available = Counter(s)
        return min(available[c] // v for c, v in Counter(target).items())
```

时间为 O(n + m)，辅助空间为 O(Σ)，Σ 为字母表大小。

## 边界与验证

目标串中重复的字符按重数消耗，任意必需字符缺失时结果为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
