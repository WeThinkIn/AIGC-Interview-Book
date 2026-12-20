# 1710. 卡车上的最大单元数

[力扣中国站原题](https://leetcode.cn/problems/maximum-units-on-a-truck/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

车上能装的箱子数量固定，从多种箱子中选择能装载的最大单元总数。

## 按单箱单元数分桶贪心装货

把同一单箱收益的箱数加在同一桶里，再从最高收益开始装入，直到车满或没有箱子。

## 为什么成立

每个箱子都占用一个位置。若车内有低收益箱而外面还有高收益箱，交换不会占更多空间且能增加总量，因此总有最优方案优先装高收益箱。

## Python 3 实现

```python
class Solution:
    def maximumUnits(self, boxTypes, truckSize):
        buckets = [0] * 1001
        for count, units in boxTypes:
            buckets[units] += count
        total = 0
        for units in range(1000, 0, -1):
            take = min(buckets[units], truckSize)
            total += take * units
            truckSize -= take
            if not truckSize:
                break
        return total
```

时间为 O(n+U)，U=1000，辅助空间为 O(U)。

## 边界与验证

货车可能装不满。最后选中的桶可只取一部分。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
