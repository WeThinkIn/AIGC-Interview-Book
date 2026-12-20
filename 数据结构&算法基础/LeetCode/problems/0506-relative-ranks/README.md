# 506. 相对名次

[力扣中国站原题](https://leetcode.cn/problems/relative-ranks/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/relative-ranks/submissions/764052872/)已核对 18/18 个用例。运行时间 4 ms，击败 **85.94%**，内存 19.8 MB，击败 95.98%。 [查看同语言对比](../../官方判题.md)

按互不相同的分数评奖，按输入顺序返回每人的结果。

## 排序下标后回填名次

按分数从高到低排列原下标，遍历排序结果时直接把奖牌或名次写回对应位置。

## 为什么成立

第 i 个下标所对应的分数之前恰好有 i 个更高分数，因此它的名次为 i+1。每个下标只写一次。

## Python 3 实现

```python
class Solution:
    def findRelativeRanks(self, score):
        out = [""] * len(score)
        medals = ("Gold Medal", "Silver Medal", "Bronze Medal")
        for rank, i in enumerate(
            sorted(range(len(score)), key=score.__getitem__, reverse=True)
        ):
            out[i] = medals[rank] if rank < 3 else str(rank + 1)
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

人数不足三人时也只给实际存在的运动员颁奖。第四名起使用十进制字符串。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
