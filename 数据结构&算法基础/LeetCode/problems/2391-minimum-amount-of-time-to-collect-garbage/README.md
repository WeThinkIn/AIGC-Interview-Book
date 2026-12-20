# 2391. 收集垃圾的最少总时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-amount-of-time-to-collect-garbage/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

三种垃圾车从首栋房子出发，行驶和收集都要耗时且不能并行，求清空全部垃圾的最短时间。

## 从最后一站倒推每条路需要经过的车辆种类

每单位垃圾固定花一分钟。再从末栋倒序维护已经遇到的垃圾种类，每段路程乘以后方仍有任务的车辆种类数，加到总时间上。

## 为什么成立

某辆车必须且只需开到该类垃圾的最后一栋房子。于是每条路恰好由后方出现过的每种车经过一次，车辆串行工作的总时间可以直接相加。

## Python 3 实现

```python
class Solution:
    def garbageCollection(self, garbage, travel):
        total = sum(map(len, garbage))
        seen = set()
        for i in range(len(garbage) - 1, 0, -1):
            seen.update(garbage[i])
            total += travel[i - 1] * len(seen)
        return total
```

时间为 O(L + n)，L 为垃圾单位总数，辅助空间为 O(1)。

## 边界与验证

第一栋房子的垃圾只需收集，无需额外行驶。某类垃圾缺失时相应车辆无需出发。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
