# 1758. 生成交替二进制字符串的最少操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-changes-to-make-alternating-binary-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每次可以翻转一个二进制字符，求使相邻字符都不同的最少次数。

## 比较两种互补的交替模式

按下标奇偶检查以零开头的交替模式，得到不匹配个数。另一种模式的不匹配数等于总长度减去这个数。

## 为什么成立

开头固定后后续每位都唯一确定。两种目标逐位相反，每个原字符只与其中一个目标不同，取较少的修改次数即可。

## Python 3 实现

```python
class Solution:
    def minOperations(self, s):
        diff = sum((i & 1) != (c == "1") for i, c in enumerate(s))
        return min(diff, len(s) - diff)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

长度为一时已经满足要求，奇偶长度都无需特判。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
