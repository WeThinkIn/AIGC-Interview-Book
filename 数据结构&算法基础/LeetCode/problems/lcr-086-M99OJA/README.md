# LCR 086. 分割回文串

[力扣中国站原题](https://leetcode.cn/problems/M99OJA/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

将字符串切成若干非空回文串，列出所有切分方案。

## 先枚举回文区间，再按起点选择下一段

分别围绕单个字符和两个字符之间的位置向外扩展，记录每个起点可用的右端点。回溯时只枚举从当前切点出发的回文区间。

## 为什么成立

每个非空回文区间有唯一的奇数或偶数中心，扩展过程会准确找到它。每种分割由从 0 走到 n 的一串端点唯一确定，因此逐段搜索能得到所有答案。

## Python 3 实现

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

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
