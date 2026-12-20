# 1560. 圆形赛道上经过次数最多的扇区

[力扣中国站原题](https://leetcode.cn/problems/most-visited-sector-in-a-circular-track/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

跑者按固定方向经过圆形赛道上若干阶段，求经过次数最多的所有扇区并按编号升序输出。

## 剔除完整圈后只看起终扇区

每个完整圈给所有扇区各增加一次，去掉这些公共贡献后，只需处理从总起点到总终点的剩余连续段。

## 为什么成立

阶段衔接处只算一次，整条路线相当于沿同一方向连续前进。去掉整圈后剩余段中的每个扇区比其余扇区多经过一次。

## Python 3 实现

```python
class Solution:
    def mostVisited(self, n, rounds):
        a, b = rounds[0], rounds[-1]
        if a <= b:
            return list(range(a, b + 1))
        return list(range(1, b + 1)) + list(range(a, n + 1))
```

时间为 O(r)，r 为输出长度，辅助空间为 O(r)，含列表拼接。

## 边界与验证

若起点与终点相同，起点仍多出现一次。跨过编号边界时先输出小编号段以保持升序。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
