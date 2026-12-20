# 1436. 旅行终点站

[力扣中国站原题](https://leetcode.cn/problems/destination-city/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

在一条无环且唯一的旅行线路中找出最终目的地。

## 找出从未作为起点的终点

收集所有出发城市，再逐条检查到达城市是否出现在出发集合中。

## 为什么成立

除最后一站外，沿途每个城市都有下一段出发记录。唯一不在出发集合中的到达城市就是终点。

## Python 3 实现

```python
class Solution:
    def destCity(self, paths):
        starts = {a for a, b in paths}
        return next(b for a, b in paths if b not in starts)
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

线路记录顺序可能被打乱，不能直接取最后一条记录的终点。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
