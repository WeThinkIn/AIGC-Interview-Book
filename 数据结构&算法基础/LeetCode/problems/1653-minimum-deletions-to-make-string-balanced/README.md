# 1653. 使字符串平衡的最少删除次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-deletions-to-make-string-balanced/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

删除尽量少的字母，让字符串中所有 a 都排在所有 b 前面。

## 比较删除当前 a 与删除此前全部 b

维护已读前缀的最少删除数与原前缀中 b 的总数。遇到 b 可直接放在末尾，遇到 a 时在删除该字符和清空此前 b 之间取小。

## 为什么成立

若保留最后的 a，前方所有 b 都必须删去，而所有 a 均可保留。若删掉最后的 a，则只需加上此前前缀的最优删除数。两种情形互斥且完整。

## Python 3 实现

```python
class Solution:
    def minimumDeletions(self, s):
        bs = removed = 0
        for c in s:
            if c == "b":
                bs += 1
            else:
                removed = min(removed + 1, bs)
        return removed
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全为同一字母的串本来就合法。累计的 b 数要按原串计算。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
