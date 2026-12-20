# 45. 跳跃游戏 II

[中国站原题](https://leetcode.cn/problems/jump-game-ii/) · 贪心算法 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/jump-game-ii/submissions/764030273/)已核对 111/111 个用例。运行时间 3 ms，击败 **92.07%**，内存 19.9 MB，击败 46.49%。 [查看同语言对比](../../官方判题.md)

保证终点可达，求到达终点所需的最少跳跃次数。

## 把每次跳跃可达的位置压缩成一层

border 表示当前跳数能够到达的最远位置，reach 表示再跳一步能够覆盖的最远位置。扫描到 border 就完成这一层，跳数加一并扩到 reach。

## 为什么成立

在当前边界之前，所有可作为下一跳起点的位置都已被考察。它们的最远落点决定了下一层的完整覆盖范围。第一次覆盖终点的层数就是最少跳数。

## Python 3

```python
class Solution:
    def jump(self, nums):
        jumps = border = reach = 0
        for i in range(len(nums) - 1):
            reach = max(reach, i + nums[i])
            if i == border:
                jumps += 1
                border = reach
                if border >= len(nums) - 1:
                    break
        return jumps
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只需扫描到倒数第二个位置，不能在终点额外增加一次跳跃。若输入不保证可达，还要检查边界是否停滞。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 跳跃游戏](../0055-jump-game/README.md) · [下一题 · 划分字母区间](../0763-partition-labels/README.md)
