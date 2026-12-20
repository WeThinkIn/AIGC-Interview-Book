# 115. 不同的子序列

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/115/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 利用剩余长度裁剪无法匹配的状态

设处理到源串第 i 个字符，目标串的已匹配长度不能超过 i，而且未匹配的字符数不能超过剩余源串长度。因此只更新这个区间中与当前字符相等的位置。由大到小更新保证同一字符不会被重复使用。时间最坏 O(mn)，辅助空间 O(n)，其中 n 是目标长度。

该 Python 3 版本已通过 2 组公开样例和 85 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from bisect import bisect_right


class Solution:
    def numDistinct(self, s, t):
        m, n = len(s), len(t)
        if m < n:
            return 0
        if n == m:
            return int(s == t)
        pos = {}
        for j, c in enumerate(t, 1):
            pos.setdefault(c, []).append(j)
        dp = [1] + [0] * n
        for i, c in enumerate(s, 1):
            indexes = pos.get(c)
            if not indexes:
                continue
            low = max(1, i - m + n)
            for k in range(bisect_right(indexes, i) - 1, -1, -1):
                j = indexes[k]
                if j < low:
                    break
                dp[j] += dp[j - 1]
        return dp[-1]
```
