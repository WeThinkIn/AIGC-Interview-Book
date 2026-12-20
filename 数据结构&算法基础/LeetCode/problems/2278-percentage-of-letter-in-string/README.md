# 2278. 字母在字符串中的百分比

[力扣中国站原题](https://leetcode.cn/problems/percentage-of-letter-in-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

计算给定字母在字符串中的百分比，结果向下取整。

## 把频数乘一百后整除

统计指定字母的出现次数，先乘一百再除以字符串长度并向下取整。

## 为什么成立

频数与总长度之比就是该字母的占比，整数整除给出百分数的精确下取整，不需要浮点近似。

## Python 3 实现

```python
class Solution:
    def percentageLetter(self, s, letter):
        return 100 * s.count(letter) // len(s)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

字符串非空。完全没有该字母时结果为零，全部相同时为一百。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
