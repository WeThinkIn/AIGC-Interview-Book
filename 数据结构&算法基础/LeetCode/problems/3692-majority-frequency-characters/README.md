# 3692. 众数频率字符

[力扣中国站原题](https://leetcode.cn/problems/majority-frequency-characters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3601-3700.md)

按出现次数把字母分组，返回不同字母最多的组，并列时返回频率较大的组。

## 对字符频数再计一次数

先统计每种字母的出现次数。再统计每个频数有多少个不同字母，按组大小和频数二元组取最大，最后收集该频数的字母。

## 为什么成立

每个出现过的字母在第二层计数中正好贡献一，因而组大小就是该频数对应的不同字符数量。按题意依次比较两个字段可唯一确定目标组。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def majorityFrequencyGroup(self, s):
        freq = Counter(s)
        groups = Counter(freq.values())
        goal = max(groups, key=lambda k: (groups[k], k))
        return "".join(c for c, v in freq.items() if v == goal)
```

时间为 O(n)，辅助空间为 O(σ)。

## 边界与验证

未出现的字母不能计入频率零的组。输出每种字母一次即可。σ 为出现过的字符种数。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
