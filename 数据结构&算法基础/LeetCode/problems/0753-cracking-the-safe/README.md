# 753. 破解保险箱

[力扣中国站原题](https://leetcode.cn/problems/cracking-the-safe/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/cracking-the-safe/submissions/764156741/)已核对 38/38 个用例。运行时间 4 ms，击败 **92.62%**，内存 19.4 MB，击败 98.36%。 [查看同语言对比](../../官方判题.md)

在 k 个符号上构造一个最短字符串，使所有长度 n 的串都恰好作为一个连续窗口出现。

## 把定长字符串覆盖转为欧拉回路

把每个长 n−1 的前缀看作顶点，追加一位并保留末尾 n−1 位就得到有向边。用显式栈构造欧拉回路，按回路顺序输出经过的边标号。

## 为什么成立

每个顶点都有 k 条入边和出边，追加目标顶点的各位就能从任意顶点到达它。每条边对应唯一的长 n 串，欧拉回路经过全部 kⁿ 条边，输出长度为 kⁿ+n−1，恰好达到窗口数要求的下界。

## Python 3 实现

```python
class Solution:
    def crackSafe(self, n, k):
        nodes = k ** (n - 1)
        next_label = [0] * nodes
        stack = [(0, "")]
        out = []
        while stack:
            u, label = stack[-1]
            if next_label[u] < k:
                d = next_label[u]
                next_label[u] += 1
                stack.append(((u * k + d) % nodes, str(d)))
            else:
                stack.pop()
                out.append(label)
        return "0" * (n - 1) + "".join(reversed(out))
```

时间为 O(kⁿ+n)，辅助空间为 O(kⁿ)。

## 边界与验证

n 为一时只有空前缀这一个顶点。退栈得到的标签需要逆序，再补回起始前缀。

本地通过 2 组公开输入和 38 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 图 · 字符串 · 欧拉路径

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
