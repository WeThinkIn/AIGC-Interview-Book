# 1298. 你能从盒子里获得的最大糖果数

[力扣中国站原题](https://leetcode.cn/problems/maximum-candies-you-can-get-from-boxes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

初始持有部分盒子，打开盒子会获得糖果、钥匙和其他盒子，求最终能拿到的最多糖果。

## 分别记录已获得的盒子与已拥有的钥匙

维护是否持有盒子、是否可开锁和是否已经排入处理队列。当得到新钥匙或新盒子时都检查这三个条件，满足条件就入队。

## 为什么成立

拿取糖果和打开盒子不会消耗其他资源，尽早打开任何可用盒子不会损失机会。队列耗尽时所有已知可继续的动作都已完成，得到最大可达集合。

## Python 3 实现

```python
class Solution:
    def maxCandies(self, status, candies, keys, containedBoxes, initialBoxes):
        n = len(status)
        have = bytearray(n)
        opened = bytearray(n)
        ready = []

        def schedule(b):
            if have[b] and status[b] and not opened[b]:
                opened[b] = 1
                ready.append(b)

        for b in initialBoxes:
            have[b] = 1
            schedule(b)
        ans = 0
        for b in ready:
            ans += candies[b]
            for k in keys[b]:
                status[k] = 1
                schedule(k)
            for c in containedBoxes[b]:
                have[c] = 1
                schedule(c)
        return ans
```

时间为 O(n+K+B)，辅助空间为 O(n)。

## 边界与验证

可能先有钥匙后拿到盒子，也可能相反。复用 status 保存已获得的开锁条件。K、B 分别为钥匙和内含盒子关系数。

本地通过 2 组公开输入和 69 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
