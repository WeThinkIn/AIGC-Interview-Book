# 943. 最短超级串

[力扣中国站原题](https://leetcode.cn/problems/find-the-shortest-superstring/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

用最短字符串同时包含给定的全部单词，允许返回任一最短解。

## 按已用单词集合与末词做状态压缩

计算有序单词对的最大首尾重叠。用位掩码表示已经拼入的词，分别保存以不同单词为结尾的最短结果。添加新词时只追加没有重叠的部分。

## 为什么成立

题目保证没有一个单词包含另一个，故按起点排序时终点也递增。相邻两词可取最大重叠，后续拼接只依赖最后一词。保留同一状态最短的前缀不会损失最优解。

## Python 3 实现

```python
class Solution:
    def shortestSuperstring(self, words):
        n = len(words)
        extra = [[""] * n for _ in words]
        for i, u in enumerate(words):
            for j, v in enumerate(words):
                k = min(len(u), len(v))
                while k and not u.endswith(v[:k]):
                    k -= 1
                extra[i][j] = v[k:]
        size = 1 << n
        dp = [[None] * n for _ in range(size)]
        for i, w in enumerate(words):
            dp[1 << i][i] = w
        for mask in range(1, size):
            rest = size - 1 - mask
            for i, text in enumerate(dp[mask]):
                if text is None:
                    continue
                left = rest
                while left:
                    bit = left & -left
                    j = bit.bit_length() - 1
                    new = dp[mask | bit]
                    part = extra[i][j]
                    if new[j] is None or len(text) + len(part) < len(new[j]):
                        new[j] = text + part
                    left -= bit
        return min(dp[-1], key=len)
```

时间为 O(n²L² + 2ⁿn³L)，计入字符串复制，辅助空间为 O(2ⁿn²L)。

## 边界与验证

L 为最大词长。单词数至多十二，这里直接存字符串方便还原答案。若只有一个词，初始状态就是答案。

本地通过 2 组公开输入和 77 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
