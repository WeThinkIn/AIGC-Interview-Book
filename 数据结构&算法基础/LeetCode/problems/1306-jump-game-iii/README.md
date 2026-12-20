# 1306. 跳跃游戏 III

[力扣中国站原题](https://leetcode.cn/problems/jump-game-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

从指定位置出发，每步按当前位置的数值向前或向后跳，判断能否到达零。

## 在有向跳转图中搜索零值

每个数组位置是一个顶点，合法的两个落点为出边。首次入栈时标记访问。

## 为什么成立

从起点沿出边发现的点一定可达。可达路径上的每个后继都会被其前驱发现，因此搜索结束仍未遇到零就无解。

## Python 3 实现

```python
class Solution:
    def canReach(self, arr, start):
        seen = bytearray(len(arr))
        stack = [start]
        seen[start] = 1
        while stack:
            i = stack.pop()
            step = arr[i]
            if not step:
                return True
            for j in (i - step, i + step):
                if 0 <= j < len(arr) and not seen[j]:
                    seen[j] = 1
                    stack.append(j)
        return False
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

先检查起点是否为零。越界不能跳，形成回路也不能反复入栈。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
