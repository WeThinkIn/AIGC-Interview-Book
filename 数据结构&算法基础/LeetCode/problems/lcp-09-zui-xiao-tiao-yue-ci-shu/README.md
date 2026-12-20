# LCP 09. 最小跳跃次数

[力扣中国站原题](https://leetcode.cn/problems/zui-xiao-tiao-yue-ci-shu/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

从首个弹簧出发，可向右跳固定距离或向左跳到任意更小下标，求最少按几次能离开数组。

## 用已扫描前缀压缩向左的多条边

按按动次数做分层广度优先搜索。每次处理唯一的向右落点，向左则只扫描此前尚未被其他节点覆盖的那段前缀。

## 为什么成立

广度优先搜索首次到达某个位置时步数最少。已检查的左侧位置都已获得不晚于本次的距离，因此跳过不会错过更短路径。扫描边界只向右移动。

## Python 3 实现

```python
class Solution:
    def minJump(self, jump):
        n = len(jump)
        seen = bytearray(n)
        seen[0] = 1
        frontier = [0]
        left = 1
        press = 0
        while frontier:
            press += 1
            nxt = []
            for x in frontier:
                y = x + jump[x]
                if y >= n:
                    return press
                if not seen[y]:
                    seen[y] = 1
                    nxt.append(y)
                if x >= left:
                    for y in range(left, x):
                        if not seen[y]:
                            seen[y] = 1
                            nxt.append(y)
                    left = x + 1
            frontier = nxt
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

当前下标可能落在已经覆盖的前缀内，此时仍要检查向右跳。跳到下标 n 就已经离开。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 线段树 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
