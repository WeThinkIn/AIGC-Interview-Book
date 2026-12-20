# 2272. 最大波动的子字符串

[力扣中国站原题](https://leetcode.cn/problems/substring-with-largest-variance/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

子串中最高出现频率和最低非零频率的差称为波动，求所有子串的最大波动。

## 合并字符位置序列，分别维护是否含少数字符

枚举有序字符对，把第一种计为一，第二种计为负一。按位置归并它们的出现序列，维护尚未包含第二种字符的连续长度和已经包含它的最佳后缀得分。

## 为什么成立

其他字符贡献为零，略过它们不改变任意两端之间的差。每遇到第二种字符，可以延长已有合法后缀，也可在前一段连续第一种字符后首次加入它。所有可能的最多与最少字符都在枚举范围内。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def largestVariance(self, s):
        pos = defaultdict(list)
        for i, x in enumerate(s):
            pos[x].append(i)
        best = 0
        for a, A in pos.items():
            for b, B in pos.items():
                if a == b or len(A) - 1 <= best:
                    continue
                i = j = free = 0
                with_b = -len(s)
                while i < len(A) or j < len(B):
                    if j == len(B) or i < len(A) and A[i] < B[j]:
                        i += 1
                        free += 1
                        with_b += 1
                    else:
                        j += 1
                        with_b = max(with_b, free) - 1
                        free = 0
                    if with_b > best:
                        best = with_b
        return best
```

时间为 O(Σn)，Σ 为不同字符数，辅助空间为 O(n)。

## 边界与验证

第二种字符至少要出现一次。若第一种字符的总数减一已无法改进当前答案，就无需检查该有序对。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 动态规划 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
