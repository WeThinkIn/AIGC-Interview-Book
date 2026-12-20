# 646. 最长数对链

[力扣中国站原题](https://leetcode.cn/problems/maximum-length-of-pair-chain/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-length-of-pair-chain/submissions/764150856/)已核对 206/206 个用例。运行时间 7 ms，击败 **86.56%**，内存 19.4 MB，击败 53.44%。 [查看同语言对比](../../官方判题.md)

按前一对右端严格小于下一对左端的规则，求最长数对链。

## 贪心选取最早结束的可接数对

按右端点排序，每次遇到可以接在当前链后的数对就采用，并更新末端。

## 为什么成立

任一最长续接方案的第一对，都可替换为当前最早结束的合法数对。替换只会让结束位置更早，后续所有数对依旧可接。

## Python 3 实现

```python
class Solution:
    def findLongestChain(self, pairs):
        last = float("-inf")
        length = 0
        for a, b in sorted(pairs, key=lambda p: p[1]):
            if a > last:
                length += 1
                last = b
        return length
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

端点相等不能衔接，判断要用严格大于。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
