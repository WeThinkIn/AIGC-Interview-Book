# 2416. 字符串的前缀分数和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-prefix-scores-of-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每个前缀的分数是以它开头的单词数，求各个单词的所有非空前缀分数之和。

## 用相邻公共前缀和单调栈合并贡献

答案等于当前词与每个词的最长公共前缀长度之和。按字典序排序，先求相邻词公共前缀。用单调栈从两侧各扫描一次，将向外延伸时相同的最小前缀长度合并计数。

## 为什么成立

共享同一前缀的词总在字典序中连续出现，所以任意两词的公共前缀长度等于它们之间所有相邻长度的最小值。栈维护所有以当前边结尾的区间最小值之和，两次扫描分别统计左、右侧贡献，再加上自身长度。

## Python 3 实现

```python
class Solution:
    def sumPrefixScores(self, words):
        n = len(words)
        idx = sorted(range(n), key=words.__getitem__)
        ans = list(map(len, words))
        common = []
        for i in range(1, n):
            x, y = words[idx[i - 1]], words[idx[i]]
            z = 0
            while z < min(len(x), len(y)) and x[z] == y[z]:
                z += 1
            common.append(z)
        for seq, align in ((range(n - 1), 1), (range(n - 2, -1, -1), 0)):
            stack = []
            total = 0
            for j in seq:
                value = common[j]
                cnt = 1
                while stack and stack[-1][0] >= value:
                    old, size = stack.pop()
                    total -= old * size
                    cnt += size
                stack.append((value, cnt))
                total += value * cnt
                ans[idx[j + align]] += total
        return ans
```

时间为 O(L + nD log(n+1))，D 为最大词长，L 为总长度，辅助空间为 O(n)，不建立逐字符节点。

## 边界与验证

重复单词仍然按各自下标计数。仅有一个词时答案就是词长。通过排序下标把结果放回原始次序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
