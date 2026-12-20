# 1573. 分割字符串的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-split-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

将二进制字符串切成三个非空连续部分，使三段中一的数量相等，统计合法切法。

## 统计两个独立切点的可选位置数

若总数不能三等分就无解。每段需要正数个一时，扫描前缀，分别数达到总数三分之一和三分之二的位置。

## 为什么成立

第一个切点必须且只需在首段目标数达到后、下一次出现一之前，第二个切点同理。两组位置天然有序，组合数等于两组大小的乘积。

## Python 3 实现

```python
class Solution:
    def numWays(self, s):
        n = len(s)
        mod = 1000000007
        count = s.count("1")
        if count % 3:
            return 0
        if not count:
            return (n - 1) * (n - 2) // 2 % mod
        unit = count // 3
        first = second = seen = 0
        for c in s:
            seen += c == "1"
            if seen == unit:
                first += 1
            if seen == 2 * unit:
                second += 1
        return first * second % mod
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全零时所有内部缝隙都可用，从 n−1 道缝中任选两道，避免生成空段。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
