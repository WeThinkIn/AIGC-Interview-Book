# 664. 奇怪的打印机

[力扣中国站原题](https://leetcode.cn/problems/strange-printer/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/strange-printer/submissions/764151870/)已核对 200/200 个用例。运行时间 38 ms，击败 **100.00%**，内存 19.2 MB，击败 61.82%。 [查看同语言对比](../../官方判题.md)

一次能在连续区间内写入同一个字符且可以覆盖，求生成目标串的最少次数。

## 缩并连续字符后枚举可共用的打印位置

先压缩相同字符的连续段。对区间首位，考虑单独打印，或与后面某个同字符位置共用最后一次写入，剩下夹在中间的部分独立完成。

## 为什么成立

相邻同字可以在每次操作中一同覆盖，压缩不影响次数。若首字符与位置 k 共用一次打印，可把右段在 k 的那次打印延伸到首位，再修复中间区间。反过来，选这次打印最终保留的下一个位置 k，中间的字符都需要在它之后写入且不能再跨过这两个位置，因此代价可以分开。

## Python 3 实现

```python
from itertools import groupby


class Solution:
    def strangePrinter(self, s):
        a = [c for c, _ in groupby(s)]
        n = len(a)
        dp = [[0] * n for _ in a]
        pos = {}
        for i in range(n - 1, -1, -1):
            same = pos.setdefault(a[i], [])
            dp[i][i] = 1
            for j in range(i + 1, n):
                best = 1 + dp[i + 1][j]
                for k in reversed(same):
                    if k > j:
                        break
                    cost = dp[i + 1][k - 1] + dp[k][j]
                    if cost < best:
                        best = cost
                dp[i][j] = best
            same.append(i)
        return dp[0][-1]
```

时间为 O(n³) 最坏，辅助空间为 O(n²)。

## 边界与验证

缓存每种字符已出现的下标，只向右查找相同字符。缩并后只剩一个字符时需要一次。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
