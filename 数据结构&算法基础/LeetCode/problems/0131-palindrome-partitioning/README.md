# 131. 分割回文串

[中国站原题](https://leetcode.cn/problems/palindrome-partitioning/) · 回溯 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/palindrome-partitioning/submissions/764029485/)已核对 32/32 个用例。运行时间 28 ms，击败 **99.58%**，内存 33.9 MB，击败 5.12%。 [查看同语言对比](../../官方判题.md)

将字符串切成若干非空回文串，列出所有切分方案。

## 先枚举回文区间，再按起点选择下一段

分别围绕单个字符和两个字符之间的位置向外扩展，记录每个起点可用的右端点。回溯时只枚举从当前切点出发的回文区间。

## 为什么成立

每个非空回文区间有唯一的奇数或偶数中心，扩展过程会准确找到它。每种分割由从 0 走到 n 的一串端点唯一确定，因此逐段搜索能得到所有答案。

## Python 3

```python
class Solution:
    def partition(self, s):
        n = len(s)
        endings = [[] for _ in s]
        for center in range(n):
            for lo, hi in ((center, center), (center, center + 1)):
                while lo >= 0 and hi < n and s[lo] == s[hi]:
                    endings[lo].append(hi + 1)
                    lo -= 1
                    hi += 1
        result, path = [], []

        def visit(start):
            if start == n:
                result.append(path.copy())
                return
            for end in endings[start]:
                path.append(s[start:end])
                visit(end)
                path.pop()

        visit(0)
        return result
```

时间为 O(n² + n·2ⁿ) 上界，辅助空间为 O(n²) 不含输出。

## 边界与验证

输入 aab 可以切成 a、a、b 或 aa、b。只做奇数中心扩展会漏掉第二种。大量相同字符会让输出本身呈指数增长。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 单词搜索](../0079-word-search/README.md) · [下一题 · N 皇后](../0051-n-queens/README.md)
