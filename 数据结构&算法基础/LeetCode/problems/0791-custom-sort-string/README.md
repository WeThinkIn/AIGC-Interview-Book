# 791. 自定义字符串排序

[力扣中国站原题](https://leetcode.cn/problems/custom-sort-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

重排字符串，使给定次序里的字符全部满足相对顺序。

## 按自定义次序消耗字符频次

统计目标串的字符频次，按自定义顺序把对应字符整组写入，再追加不受约束的剩余字符。

## 为什么成立

每个受约束字符只在它所属的一组出现，先后次序由给定顺序决定。余下字符不参与约束，把它们放在末尾仍合法。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def customSortString(self, order, s):
        freq = Counter(s)
        out = [c * freq.pop(c, 0) for c in order]
        out.extend(c * n for c, n in freq.items())
        return "".join(out)
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

频次取出后要删掉该键，避免剩余阶段重复输出。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
