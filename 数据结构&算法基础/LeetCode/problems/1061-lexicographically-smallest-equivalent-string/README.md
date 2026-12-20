# 1061. 按字典序排列最小的等效字符串

[力扣中国站原题](https://leetcode.cn/problems/lexicographically-smallest-equivalent-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

将两个字符串对应位置的字符视为等价，求基础串可以替换得到的最小字典序字符串。

## 始终用最小字母作为等价类代表

为每个字母建立并查集，合并两个等价类时将较大代表接到较小代表。最后逐个替换基础串字符。

## 为什么成立

等价关系的传递闭包恰好形成连通分量，按代表大小合并能让根一直等于类内最小字母。各位置独立选最小值即可最小化整串。

## Python 3 实现

```python
class Solution:
    def smallestEquivalentString(self, s1, s2, baseStr):
        parent = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}

        def find(c):
            while c != parent[c]:
                parent[c] = parent[parent[c]]
                c = parent[c]
            return c

        for x, y in zip(s1, s2):
            a, b = find(x), find(y)
            if a > b:
                a, b = b, a
            parent[b] = a
        return "".join(find(c) for c in baseStr)
```

时间为 固定字母表下 O(n+m)，辅助空间为 O(1)，不含输出。

## 边界与验证

未出现在等价关系中的字母单独成类，保持不变。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
