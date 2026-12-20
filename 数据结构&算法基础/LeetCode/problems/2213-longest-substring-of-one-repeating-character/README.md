# 2213. 由单个字符重复的最长子字符串

[力扣中国站原题](https://leetcode.cn/problems/longest-substring-of-one-repeating-character/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

多次修改字符串的单个位置，每次求修改后相同字符连续出现的最大长度。

## 线段树同时维护等字符前缀、后缀与内部最长段

树节点记录区间长度、左右边界字符、最长同字符前后缀和区间最优值。合并时检查两侧边界能否相连，只在对应一侧完全相同时扩展跨界前后缀。

## 为什么成立

任一最长段要么完全落在某个子区间内，要么由左后缀与右前缀相接组成。节点信息覆盖这三种选择。单点修改只影响到根的祖先链，若某一层的全部字段未变，更高层也不会变。

## Python 3 实现

```python
class Solution:
    def longestRepeating(self, s, queryCharacters, queryIndices):
        n = len(s)
        size = 1 << (n - 1).bit_length()
        tree = [None] * (size * 2)

        def join(a, b):
            if a is None:
                return b
            if b is None:
                return a
            x, al, ar, ap, asuf, am = a
            y, bl, br, bp, bsuf, bm = b
            best = max(am, bm)
            if ar == bl:
                best = max(best, asuf + bp)
                if ap == x:
                    ap += bp
                if bsuf == y:
                    bsuf += asuf
            return x + y, al, br, ap, bsuf, best

        for i, c in enumerate(s, size):
            tree[i] = (1, c, c, 1, 1, 1)
        for i in range(size - 1, 0, -1):
            tree[i] = join(tree[i * 2], tree[i * 2 + 1])
        ans = []
        for i, c in zip(queryIndices, queryCharacters):
            p = size + i
            if tree[p][1] != c:
                tree[p] = (1, c, c, 1, 1, 1)
                p >>= 1
                while p:
                    value = join(tree[2 * p], tree[2 * p + 1])
                    if tree[p] == value:
                        break
                    tree[p] = value
                    p >>= 1
            ans.append(tree[1][-1])
        return ans
```

时间为 O(n+q log(n+1))，辅助空间为 O(n) 不计输出。

## 边界与验证

右前缀和左后缀能否相加取决于边界字符。用空节点填补叶子数组的尾部，合并时直接跳过。q 为修改次数。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

线段树 · 数组 · 字符串 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
