# 2405. 子字符串的最优划分

[力扣中国站原题](https://leetcode.cn/problems/optimal-partition-of-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

把非空字符串分成尽量少的连续片段，每段内部的字符都只能出现一次。

## 在当前段首次出现重复时切开

维护当前段已经出现的字符。新字符重复就从它开始新的一段，否则继续向右扩展。

## 为什么成立

贪心第一段是最长合法前缀，其他可行划分的第一段不可能更长。将其边界向右推进到贪心边界，后面只需删掉已吸收的前缀，不会增加段数。剩余后缀同理。

## Python 3 实现

```python
class Solution:
    def partitionString(self, s):
        seen = set()
        parts = 1
        for c in s:
            if c in seen:
                parts += 1
                seen.clear()
            seen.add(c)
        return parts
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母种数。

## 边界与验证

重复字符要加入新段，不能在清空集合后跳过。没有重复时只需要一段。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
