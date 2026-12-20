# 205. 同构字符串

[力扣中国站原题](https://leetcode.cn/problems/isomorphic-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/isomorphic-strings/submissions/764039593/)已核对 49/49 个用例。运行时间 2 ms，击败 **95.32%**，内存 19.2 MB，击败 14.73%。 [查看同语言对比](../../官方判题.md)

判断两个等长字符串是否能通过字符间的一一替换互相得到。

## 比较字符集合和位置配对集合的大小

将对应位置的字符组成二元组，统计不同配对的数量，再分别统计两边不同字符数。三者相等时存在双射。

## 为什么成立

每个原字符至少参与一组配对。配对数等于原字符数意味着每个原字符只有一个对应字符，另一边同理。两个方向都唯一，就得到一一映射。σ 为字符表大小。

## Python 3 实现

```python
class Solution:
    def isIsomorphic(self, s, t):
        if len(s) != len(t):
            return False
        return len(set(s)) == len(set(t)) == len(set(zip(s, t)))
```

时间为 期望 O(n)，辅助空间为 O(min(n, σ²))。

## 边界与验证

只检查单方向会放过多个字符映射到相同字符的情形。非同构输入中，同一字符能参与多组配对，因此配对集合最多可以达到字符表大小的平方。

本地通过 3 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
