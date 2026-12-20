# 55. 跳跃游戏

[中国站原题](https://leetcode.cn/problems/jump-game/) · 贪心算法 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/jump-game/submissions/764032019/)已核对 178/178 个用例。运行时间 10 ms，击败 **98.25%**，内存 20.4 MB，击败 8.73%。 [查看同语言对比](../../官方判题.md)

从数组首位开始，每个元素给出该处最大前进步长，判断能否到达末尾。

## 维护连续可到达区间的右端

用 reach 记录已扫描位置能覆盖的最远下标。扫描到 i 时，若 i 超出 reach 则存在无法跨过的空隙，否则用 i+nums[i] 扩展边界。

## 为什么成立

题目允许跳任意不超过上限的步数，因此已能到达的位置构成连续前缀。若某处第一次落在边界外，之前任何起点都不能跳到它或越过它。

## Python 3

```python
class Solution:
    def canJump(self, nums):
        reach = 0
        for i, jump in enumerate(nums):
            if i > reach:
                return False
            reach = max(reach, i + jump)
            if reach >= len(nums) - 1:
                return True
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 从末尾反推最近的可达位置

把末尾视为第一个可到达终点的位置。从右向左扫描，只要当前位置可以一步到达已经记录的位置，就把目标左移到当前下标。

在已扫描的后缀中，目标始终是最靠左的可行位置。若一步连它都够不到，也不可能直接跳到更右边的可行位置。

时间为 O(n)，辅助空间为 O(1)。只比较步长是否足够，不必穷举所有跳法。数组只有一个值时不需要起跳。

```python
class Solution:
    def canJump(self, nums):
        goal = len(nums) - 1
        for i in range(goal - 1, -1, -1):
            if nums[i] >= goal - i:
                goal = i
        return goal == 0
```

## 边界与验证

零步长位置未必会阻断路径，例如 [2,0,1] 能从首位越过零。单元素数组已经到达终点。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 买卖股票的最佳时机](../0121-best-time-to-buy-and-sell-stock/README.md) · [下一题 · 跳跃游戏 II](../0045-jump-game-ii/README.md)
