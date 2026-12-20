# 2079. 给植物浇水

[力扣中国站原题](https://leetcode.cn/problems/watering-plants/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

从河边依次浇灌每株植物，水不足时返回河边装满，求总步数。

## 将正常前进路程与每次补水往返分开

先算一路向前到最后一株的步数。准备浇第 i 株时若水不够，额外增加从上一株回到河边再回到上一株的距离，然后重置水量并扣除本株需求。

## 为什么成立

上一株位于 i−1，河边在负一，两者相距 i。补水多走的往返恰好是 2i，由上一株向当前株走的一步已经计入正常前进路程。

## Python 3 实现

```python
class Solution:
    def wateringPlants(self, plants, capacity):
        water = capacity
        steps = len(plants)
        for i, x in enumerate(plants):
            if water < x:
                steps += 2 * i
                water = capacity
            water -= x
        return steps
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

剩余水量恰够时不补水。完成最后一株后无需返回河边。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
