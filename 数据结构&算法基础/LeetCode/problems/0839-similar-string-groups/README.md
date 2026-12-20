# 839. 相似字符串组

[力扣中国站原题](https://leetcode.cn/problems/similar-string-groups/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给定一组互为字母异位词的字符串，将可经若干次相似关系连通的词划为一组，求组数。

## 检查至多两个失配位置并合并连通组

先去重，再枚举不同分量中的词对。逐字符比较，一旦发现三个不同位置就停止。未超过两处差异时把分量合并。

## 为什么成立

因为字母频数相同，一个位置不可能单独出错。只有两个不同位置时，对调它们必能得到另一串。并查集维护全部相似边的传递闭包。

## Python 3 实现

```python
class Solution:
    def numSimilarGroups(self, strs):
        items = list(set(strs))
        n = len(items)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        count = n
        for i, a in enumerate(items):
            for j in range(i):
                x, y = root(i), root(j)
                if x == y:
                    continue
                diff = 0
                for u, v in zip(a, items[j]):
                    if u != v:
                        diff += 1
                        if diff > 2:
                            break
                else:
                    parent[x] = y
                    count -= 1
        return count
```

时间为 O(n²(L+log n)) 摊还上界，辅助空间为 O(n)。

## 边界与验证

题目保证全部输入互为字母异位词，否则两处失配也可能无法交换得到。L 是字符串长度。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
