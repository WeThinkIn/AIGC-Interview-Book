# 2399. 检查相同字母间的距离

[力扣中国站原题](https://leetcode.cn/problems/check-distances-between-same-letters/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每种出现过的字母都恰好出现两次，检查两次出现之间的字符数是否符合给定距离表。

## 记录首次下标并在第二次出现时核对

先记录每个字母的第一次出现位置，遇到第二次时用当前下标减首次下标再减一，与该字母要求的距离比较。

## 为什么成立

每个出现过的字母仅形成一对位置，两个端点之间的字符数恰为下标差减一。所有这样的配对通过就等价于整串符合要求。

## Python 3 实现

```python
class Solution:
    def checkDistances(self, s, distance):
        seen = {}
        for i, c in enumerate(s):
            if c in seen:
                if i - seen[c] - 1 != distance[ord(c) - 97]:
                    return False
            else:
                seen[c] = i
        return True
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母表大小。

## 边界与验证

相邻出现的字母间距为零。未出现的字母无需检查表中数值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
