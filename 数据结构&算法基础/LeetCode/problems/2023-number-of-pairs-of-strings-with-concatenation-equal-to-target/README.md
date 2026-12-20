# 2023. 连接后等于目标字符串的字符串对

[力扣中国站原题](https://leetcode.cn/problems/number-of-pairs-of-strings-with-concatenation-equal-to-target/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

统计由两个不同下标字符串按顺序拼接成目标的有序对数。

## 枚举目标串切点并扣除同下标配对

统计每个原字符串的频次。枚举目标串分成两个非空部分的所有位置，用前缀频次乘后缀频次，相同字符串的第二次选择要少一份。

## 为什么成立

每个合法有序对的第一串长度唯一确定切点。两串内容不同时下标一定不同，相同时要排除刚选的那个位置，除此之外选择独立。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numOfPairs(self, nums, target):
        freq = Counter(nums)
        ans = 0
        for i in range(1, len(target)):
            a, b = target[:i], target[i:]
            ans += freq[a] * (freq[b] - (a == b))
        return ans
```

时间为 O(L+t²) 期望，L 为输入串总长，t 为目标长度，辅助空间为 O(n+t)。

## 边界与验证

不允许空的前缀或后缀。重复数字串的不同位置分别计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
