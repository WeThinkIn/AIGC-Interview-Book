# 767. 重构字符串

[力扣中国站原题](https://leetcode.cn/problems/reorganize-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

重排字符串使相邻字符不相同，无法完成时返回空串。

## 先填最高频字符，再隔位放置

最高频字符先占下标为偶数的位置，剩余字符按组继续隔位放。偶数位置填完之后从下标一开始填奇数位置。

## 为什么成立

出现次数超过向上取整的一半时，其他字符不足以把它们隔开。否则最高频字符不会跨越奇偶两段；其他组若跨越，组长严格小于偶数位置总数，因此偶数尾部和奇数开头也不相邻。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def reorganizeString(self, s):
        counts = Counter(s)
        top = max(counts, key=counts.get)
        if counts[top] > (len(s) + 1) // 2:
            return ""
        out = [""] * len(s)
        i = 0
        for c, n in [(top, counts.pop(top)), *counts.items()]:
            for _ in range(n):
                if i >= len(s):
                    i = 1
                out[i] = c
                i += 2
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

同频最大字符可能有多个，先任选一个最高频字符即可。题目允许返回任一合法排列。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
