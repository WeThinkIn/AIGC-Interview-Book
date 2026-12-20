# 551. 学生出勤记录 I

[力扣中国站原题](https://leetcode.cn/problems/student-attendance-record-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/student-attendance-record-i/submissions/764054593/)已核对 115/115 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 37.50%。 [查看同语言对比](../../官方判题.md)

判断学生的出勤记录是否满足奖励条件。

## 全局次数与连续片段分别检查

统计缺勤字符总数，再检查是否出现连续三个迟到字符。

## 为什么成立

一次及以下缺勤满足第一项，任意长度至少为三的连续迟到都会包含一个长度三的片段，两个条件合取即为答案。

## Python 3 实现

```python
class Solution:
    def checkRecord(self, s):
        return s.count("A") < 2 and "LLL" not in s
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

分散的迟到不应累计成连续迟到；分散的缺勤则需要合并统计。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
