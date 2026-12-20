# 1575. 统计所有可行路径

[力扣中国站原题](https://leetcode.cn/problems/count-all-possible-routes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

可以反复访问城市，求耗油不超过限制、从起点到终点的不同路线总数。

## 按当前城市和剩余油量记忆化计数

对城市和剩余油量记忆化。若到终点的直线距离已超出剩余油量就返回零。当前位于终点时可选择结束，另加所有合法下一步的后续方案。

## 为什么成立

所有城市位置不同，任何一步都消耗正油量，状态依赖严格递减。每条非空路线都有唯一的第一步，按第一步分类相加不会重复。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def countRoutes(self, locations, start, finish, fuel):
        mod = 1000000007
        n = len(locations)
        g = [
            [
                (j, abs(x - y))
                for j, y in enumerate(locations)
                if i != j and abs(x - y) <= fuel
            ]
            for i, x in enumerate(locations)
        ]

        @lru_cache(None)
        def ways(i, left):
            if abs(locations[i] - locations[finish]) > left:
                return 0
            count = int(i == finish)
            for j, d in g[i]:
                if d <= left:
                    count += ways(j, left - d)
            return count % mod

        return ways(start, fuel)
```

时间为 O(n²F)，F 为初始油量，辅助空间为 O(nF+n²)。

## 边界与验证

起点等于终点时包含不移动的方案。到达终点后仍可出发再返回，不能提前停止搜索。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
