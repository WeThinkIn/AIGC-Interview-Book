# 1340. 跳跃游戏 V

[力扣中国站原题](https://leetcode.cn/problems/jump-game-v/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每次在距离 d 内跳到更低处，途中不能越过不低于起点的位置，求最多访问的位置数。

## 按高度分组弹栈并更新最近的更高点

用非递增栈保存还没遇到右侧更高点的位置。相同高度整组弹出，分别把最长路径传给两侧最近且距离足够近的更高点。

## 为什么成立

若一次合法跳跃的起点比落点同侧最近的更高点更远，则可以先跳到该中间点，再跳到落点，距离仍合法且多走一步。因此最长路径只需考虑最近更高点。弹出时所有可用的更低邻居已完成更新。

## Python 3 实现

```python
class Solution:
    def maxJumps(self, arr, d):
        n = len(arr)
        dp = [1] * n
        stack = []
        for i in range(n + 1):
            while stack and (i == n or arr[stack[-1]] < arr[i]):
                h = arr[stack[-1]]
                group = []
                while stack and arr[stack[-1]] == h:
                    group.append(stack.pop())
                for j in group:
                    if stack and j - stack[-1] <= d:
                        dp[stack[-1]] = max(dp[stack[-1]], dp[j] + 1)
                    if i < n and i - j <= d:
                        dp[i] = max(dp[i], dp[j] + 1)
            stack.append(i)
        return max(dp)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

等高位置互相不能跳。整组弹完再看左边界，避免等高点遮住真正的更高位置。末尾还要清空栈。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
