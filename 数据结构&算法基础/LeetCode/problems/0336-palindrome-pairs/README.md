# 336. 回文对

[力扣中国站原题](https://leetcode.cn/problems/palindrome-pairs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/palindrome-pairs/submissions/764045101/)已核对 136/136 个用例。运行时间 1469 ms，击败 **98.31%**，内存 31.4 MB，击败 42.37%。 [查看同语言对比](../../官方判题.md)

在一组互不相同的词中，找出按次序拼接后为回文的所有不同下标对。

## 压缩前缀树匹配短词，前缀函数判断剩余回文

把词存入压缩前缀树。逆读一个长词时，沿途结束的短词都能抵消它的后缀，只需检查未匹配前缀是否回文。用原词、分隔符和反串的前缀函数列出全部回文前缀长度。再翻转所有词处理长词在前的情况。

## 为什么成立

短词在左侧时，回文迫使它逐字匹配右词后缀的逆序，剩余部分必须自身回文，这两个条件也足够。两次搜索按长短关系分工，第二次排除等长即可去重。压缩边的比较与拆分总量受每次插入和查询消耗的字符数约束。

## Python 3 实现

```python
class Solution:
    def palindromePairs(self, words):
        def pal_lengths(w):
            t = w + "#" + w[::-1]
            pi = [0] * len(t)
            j = 0
            for i in range(1, len(t)):
                while j and t[i] != t[j]:
                    j = pi[j - 1]
                if t[i] == t[j]:
                    j += 1
                pi[i] = j
            lengths = {0}
            while j:
                lengths.add(j)
                j = pi[j - 1]
            return lengths

        def scan(items, flip):
            edges = [{}]
            ends = [-1]
            for i, w in enumerate(items):
                pos = node = 0
                while pos < len(w):
                    edge = edges[node].get(w[pos])
                    if not edge:
                        break
                    label, start, end, child = edge
                    k = 1
                    while (
                        start + k < end
                        and pos + k < len(w)
                        and label[start + k] == w[pos + k]
                    ):
                        k += 1
                    if start + k < end:
                        mid = len(edges)
                        edges.append({label[start + k]: (label, start + k, end, child)})
                        ends.append(-1)
                        edges[node][w[pos]] = (label, start, start + k, mid)
                        child = mid
                    node = child
                    pos += k
                if pos < len(w):
                    leaf = len(edges)
                    edges.append({})
                    ends.append(i)
                    edges[node][w[pos]] = (w, pos, len(w), leaf)
                else:
                    ends[node] = i
            for i, w in enumerate(items):
                lengths = pal_lengths(w)
                rev = w[::-1]
                node = pos = 0
                while True:
                    j = ends[node]
                    if (
                        j >= 0
                        and j != i
                        and len(w) - pos in lengths
                        and (not flip or pos < len(w))
                    ):
                        output.append([i, j] if flip else [j, i])
                    if pos == len(w):
                        break
                    edge = edges[node].get(rev[pos])
                    if not edge:
                        break
                    label, start, end, child = edge
                    if pos + end - start > len(rev) or not rev.startswith(
                        label[start:end], pos
                    ):
                        break
                    pos += end - start
                    node = child

        output = []
        scan(words, False)
        scan([w[::-1] for w in words], True)
        return output
```

时间为 期望 O(S+P)，S 为输入总字符数加单词数，P 为输出对数，辅助空间为 O(S)，不计输出。

## 边界与验证

空词可在根节点结束，空前缀也算回文。必须排除自身下标。

本地通过 3 组公开输入和 78 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
