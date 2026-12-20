# 2055. 蜡烛之间的盘子

[力扣中国站原题](https://leetcode.cn/problems/plates-between-candles/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每次查询一个闭区间，求其中左右两侧都存在区间内蜡烛的盘子数。

## 预处理最近蜡烛位置和盘子前缀和

两遍扫描得到每个位置向右和向左最近的蜡烛。查询时定位区间第一支和最后一支蜡烛，再用前缀和相减。

## 为什么成立

有两侧蜡烛的盘子一定在这两支最外侧蜡烛之间，中间的每个盘子也必然满足条件。端点本身是蜡烛，不会多计。

## Python 3 实现

```python
class Solution:
    def platesBetweenCandles(self, s, queries):
        n = len(s)
        prev = [-1] * n
        nxt = [n] * n
        count = [0] * (n + 1)
        last = -1
        for i, c in enumerate(s):
            if c == "|":
                last = i
            prev[i] = last
            count[i + 1] = count[i] + (c == "*")
        last = n
        for i in range(n - 1, -1, -1):
            if s[i] == "|":
                last = i
            nxt[i] = last
        ans = []
        for l, r in queries:
            a, b = nxt[l], prev[r]
            ans.append(count[b] - count[a] if a < b else 0)
        return ans
```

时间为 O(n+q)，辅助空间为 O(n)，不计输出。

## 边界与验证

区间中不足两支蜡烛时，左右界不会严格递增，直接返回零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
