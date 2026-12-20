# 2901. 最长相邻不相等子序列 II

[力扣中国站原题](https://leetcode.cn/problems/longest-unequal-adjacent-groups-subsequence-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2901-3000.md)

寻找最长的词序列，要求下标递增、相邻分组不同，且相邻单词等长并恰好相差一个字符。

## 按掩去一个字符的模式保存不同分组的前两名

把每个词的各个位置依次替换成占位符。对同一个模式，只保留来自不同分组的两条最长链。查询完当前词的所有模式后更新记录，并保存前驱用于回溯。

## 为什么成立

输入词互不相同，共享一个模式恰好说明它们只在被掩去的位置不同。当前分组最多排除一个最优来源，两个不同分组的最好结果已经足够。L 为最大词长。

## Python 3 实现

```python
class Solution:
    def getWordsInLongestSubsequence(self, words, groups):
        best = {}
        length = [1] * len(words)
        parent = [-1] * len(words)
        for i, w in enumerate(words):
            keys = [w[:p] + "*" + w[p + 1 :] for p in range(len(w))]
            for key in keys:
                for j in best.get(key, ()):
                    if groups[j] != groups[i] and length[j] + 1 > length[i]:
                        length[i] = length[j] + 1
                        parent[i] = j
            for key in keys:
                options = [j for j in best.get(key, ()) if groups[j] != groups[i]]
                same = next((j for j in best.get(key, ()) if groups[j] == groups[i]), i)
                options.append(i if length[i] > length[same] else same)
                options.sort(key=length.__getitem__, reverse=True)
                best[key] = options[:2]
        last = max(range(len(words)), key=length.__getitem__)
        out = []
        while last >= 0:
            out.append(words[last])
            last = parent[last]
        return out[::-1]
```

时间为 期望 O(nL²)，辅助空间为 O(nL²) 含模式键。

## 边界与验证

计算完当前词的最长链后才能写入模式表。对同组的旧记录，必须保留两条链中更长的一条。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
